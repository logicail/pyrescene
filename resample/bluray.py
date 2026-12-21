#!/usr/bin/env python
# -*- coding: utf-8 -*-

# Copyright (c) 2026 pyReScene
#
# Permission is hereby granted, free of charge, to any person
# obtaining a copy of this software and associated documentation
# files (the "Software"), to deal in the Software without
# restriction, including without limitation the rights to use,
# copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the
# Software is furnished to do so, subject to the following
# conditions:
#
# The above copyright notice and this permission notice shall be
# included in all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
# EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES
# OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND
# NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT
# HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY,
# WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
# FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR
# OTHER DEALINGS IN THE SOFTWARE.

"""Rebuild MKV samples from MPEG transport streams.

COMPLETE.BLURAY releases pack a disc image (.iso) or loose .m2ts files,
but their samples are often an MKV remux made with mkvmerge. The sample's
track data is then not stored contiguously in the main file: it is cut into
transport stream packets, wrapped in PES headers and, for H.264/HEVC,
stored with start codes instead of the length prefixes Matroska uses.

This module finds the transport streams (inside a UDF image when needed),
demultiplexes them and converts each elementary stream the way mkvmerge
does, so the sample's tracks can be located with their signatures and
extracted for the normal MKV rebuild."""

from __future__ import division

import struct
import tempfile

from rescene.utility import is_rar, show_spinner, remove_spinner
from rescene.rarstream import RarStream

SECTOR = 2048

S_SHORT_LE = struct.Struct("<H")
S_LONG_LE = struct.Struct("<I")
S_QUAD_LE = struct.Struct("<Q")

# Matroska codec IDs whose frames mkvmerge stores as length prefixed NAL
# units while the transport stream stores them in Annex B byte stream format
AVC_CODECS = ("V_MPEG4/ISO/AVC",)
HEVC_CODECS = ("V_MPEGH/ISO/HEVC",)

# NAL unit types mkvmerge drops when converting a byte stream:
# access unit delimiters and filler data
AVC_DROPPED_NALS = (9, 12)
HEVC_DROPPED_NALS = (35, 38)

# extra ES bytes kept per PID: enough to back up from a match to the
# start of its access unit
TAIL_SIZE = 0x10000

class UdfError(ValueError):
	pass

def open_main(path, archived_file_name=""):
	if is_rar(path):
		return RarStream(path, archived_file_name)
	return open(path, "rb")

# UDF -------------------------------------------------------------------------
class Udf(object):
	"""Minimal read only UDF reader (1.02 - 2.60) for disc images.
	Supports the metadata partition used by Blu-ray discs (UDF 2.50+)."""
	def __init__(self, stream):
		self.stream = stream
		avdp = self._sector(256)
		if len(avdp) < SECTOR or S_SHORT_LE.unpack_from(avdp, 0)[0] != 2:
			raise UdfError("No UDF anchor volume descriptor pointer")
		length, location = struct.unpack_from("<II", avdp, 16)

		self.part_start = None
		self.fsd_location = None  # (lbn, partition reference)
		self.metadata_file_lbn = None
		self.metadata_partition = None
		for i in range(length // SECTOR):
			desc = self._sector(location + i)
			tag = S_SHORT_LE.unpack_from(desc, 0)[0]
			if tag == 5:  # Partition Descriptor
				self.part_start = S_LONG_LE.unpack_from(desc, 188)[0]
			elif tag == 6:  # Logical Volume Descriptor
				_, lbn, part = struct.unpack_from("<IIH", desc, 248)
				self.fsd_location = (lbn, part)
				(map_table_length, map_count) = struct.unpack_from(
					"<II", desc, 264)
				offset = 440
				raw = bytearray(desc)
				for part_ref in range(map_count):
					map_type, map_length = raw[offset], raw[offset + 1]
					pmap = desc[offset:offset + map_length]
					if (map_type == 2 and
					    b"*UDF Metadata Partition" in pmap):
						self.metadata_partition = part_ref
						self.metadata_file_lbn = S_LONG_LE.unpack_from(
							pmap, 40)[0]
					offset += map_length
			elif tag == 8:  # Terminating Descriptor
				break
		if self.part_start is None or self.fsd_location is None:
			raise UdfError("Incomplete UDF volume descriptor sequence")

		self.metadata_extents = None
		if self.metadata_file_lbn is not None:
			entry = self._sector(self.part_start + self.metadata_file_lbn)
			self.metadata_extents = [
				(self.part_start + lbn, length) for length, lbn, _ in
				self._allocation_descriptors(entry, 0)]

	def _sector(self, number, count=1):
		self.stream.seek(number * SECTOR)
		return self.stream.read(SECTOR * count)

	def _physical(self, lbn, partition):
		"""Absolute sector number of a logical block."""
		if (self.metadata_extents is not None and
		    partition == self.metadata_partition):
			offset = lbn * SECTOR
			for start, length in self.metadata_extents:
				if offset < length:
					return start + offset // SECTOR
				offset -= length
			raise UdfError("Block outside of the metadata partition")
		return self.part_start + lbn

	def _allocation_descriptors(self, entry, partition):
		"""Yields (length, lbn, partition) of a (Extended) File Entry."""
		tag = S_SHORT_LE.unpack_from(entry, 0)[0]
		if tag == 261:  # File Entry
			ea_length, ad_length = struct.unpack_from("<II", entry, 168)
			offset = 176
		elif tag == 266:  # Extended File Entry
			ea_length, ad_length = struct.unpack_from("<II", entry, 208)
			offset = 216
		else:
			raise UdfError("Not a file entry: tag %d" % tag)
		offset += ea_length
		end = offset + ad_length
		ad_type = S_SHORT_LE.unpack_from(entry, 34)[0] & 7
		if ad_type == 0:  # short_ad
			while offset + 8 <= end:
				length, lbn = struct.unpack_from("<II", entry, offset)
				offset += 8
				if not length & 0x3FFFFFFF:
					break
				yield length & 0x3FFFFFFF, lbn, partition
		elif ad_type == 1:  # long_ad
			while offset + 16 <= end:
				length, lbn, part = struct.unpack_from("<IIH", entry, offset)
				offset += 16
				if not length & 0x3FFFFFFF:
					break
				yield length & 0x3FFFFFFF, lbn, part
		else:
			raise UdfError("Unsupported allocation descriptor type %d" %
			               ad_type)

	def _entry(self, lbn, partition):
		return self._sector(self._physical(lbn, partition))

	def _directory(self, entry, partition):
		data = b""
		for length, lbn, part in self._allocation_descriptors(
				entry, partition):
			sectors = (length + SECTOR - 1) // SECTOR
			data += self._sector(self._physical(lbn, part), sectors)[:length]
		offset = 0
		while offset + 38 <= len(data):
			if S_SHORT_LE.unpack_from(data, offset)[0] != 257:
				break
			characteristics = bytearray(data)[offset + 18]
			fi_length = bytearray(data)[offset + 19]
			_, lbn, part = struct.unpack_from("<IIH", data, offset + 20)
			iu_length = S_SHORT_LE.unpack_from(data, offset + 36)[0]
			start = offset + 38 + iu_length
			identifier = data[start:start + fi_length]
			offset += (38 + iu_length + fi_length + 3) & ~3
			if characteristics & 8:  # parent directory
				continue
			if identifier[:1] == b"\x08":
				name = identifier[1:].decode("latin-1")
			elif identifier[:1] == b"\x10":
				name = identifier[1:].decode("utf-16-be")
			else:
				name = ""
			yield name, bool(characteristics & 2), lbn, part

	def files(self):
		"""Yields (path, size, [(byte offset, length), ...])."""
		fsd = self._entry(*self.fsd_location)
		_, lbn, part = struct.unpack_from("<IIH", fsd, 400)
		todo = [("", lbn, part)]
		while todo:
			path, lbn, part = todo.pop()
			entry = self._entry(lbn, part)
			for name, is_dir, ilbn, ipart in self._directory(entry, part):
				full_path = path + "/" + name
				if is_dir:
					todo.append((full_path, ilbn, ipart))
					continue
				file_entry = self._entry(ilbn, ipart)
				size = S_QUAD_LE.unpack_from(file_entry, 56)[0]
				extents = [(self._physical(l, p) * SECTOR, length)
				           for length, l, p in
				           self._allocation_descriptors(file_entry, ipart)]
				yield full_path, size, extents

# Transport stream ------------------------------------------------------------
def _packet_size(head):
	"""192 for M2TS (Blu-ray), 188 for plain TS, else 0."""
	head = bytearray(head)
	for size, sync in ((192, 4), (188, 0)):
		if (len(head) >= size * 3 + sync and
		    all(head[sync + size * i] == 0x47 for i in range(3))):
			return size
	return 0

def find_transport_streams(stream):
	"""Returns a list of (name, packet size, [(offset, length), ...])
	with the largest stream first. The stream is either a transport stream
	itself or a disc image with .m2ts files."""
	stream.seek(0)
	size = _packet_size(stream.read(192 * 3 + 4))
	if size:
		stream.seek(0, 2)
		return [("", size, [(0, stream.tell())])]

	try:
		udf = Udf(stream)
		entries = list(udf.files())
	except (UdfError, struct.error, IndexError):
		return []
	result = []
	for path, file_size, extents in entries:
		if not path.lower().endswith((".m2ts", ".mts", ".ts")):
			continue
		if not extents:
			continue
		stream.seek(extents[0][0])
		size = _packet_size(stream.read(192 * 3 + 4))
		if size:
			result.append((path, size, extents, file_size))
	result.sort(key=lambda r: -r[3])
	return [r[:3] for r in result]

def is_transport_stream_container(path, archived_file_name=""):
	try:
		stream = open_main(path, archived_file_name)
	except Exception:
		return False
	try:
		return bool(find_transport_streams(stream))
	finally:
		stream.close()

def _read_extents(stream, extents, chunk_size):
	"""Yields (file offset, data) chunks of the extents."""
	for offset, length in extents:
		stream.seek(offset)
		done = 0
		while done < length:
			data = stream.read(min(chunk_size, length - done))
			if not data:
				return
			yield offset + done, data
			done += len(data)

def logical_offset(extents, file_offset):
	"""Offset in the transport stream of a position in the main file."""
	done = 0
	for offset, length in extents:
		if offset <= file_offset < offset + length:
			return done + file_offset - offset
		done += length
	raise ValueError("Position not in the transport stream")

def extents_from(extents, start):
	"""The extents of the transport stream from offset start on."""
	result = []
	for offset, length in extents:
		if start >= length:
			start -= length
			continue
		result.append((offset + start, length - start))
		start = 0
	return result

DEMUX_PACKETS = 32768

def demux(stream, extents, packet_size, packets_per_chunk=None):
	"""Yields (file offset of chunk, {pid: elementary stream bytes})
	with the PES payload of all PES carrying PIDs."""
	if packets_per_chunk is None:
		packets_per_chunk = DEMUX_PACKETS
	sync = packet_size - 188
	chunk_size = packet_size * packets_per_chunk
	pes_pids = {}  # pid -> True (PES stream) or False (tables, ...)
	leftover = b""
	leftover_offset = 0
	for offset, data in _read_extents(stream, extents, chunk_size):
		if leftover:
			data = leftover + data
			offset = leftover_offset
		usable = len(data) - len(data) % packet_size
		leftover = data[usable:]
		leftover_offset = offset + usable
		buffers = {}
		mv = memoryview(data)
		for o in range(sync, usable, packet_size):
			b1 = data[o + 1:o + 4]
			(b1, b2, b3) = bytearray(b1)
			if b1 & 0x80:  # transport error indicator
				continue
			pid = ((b1 & 0x1F) << 8) | b2
			if pid == 0x1FFF or not b3 & 0x10:  # null packet / no payload
				continue
			start = o + 4
			if b3 & 0x20:  # adaptation field
				start += 1 + bytearray(data[start:start + 1])[0]
			end = o + 188
			if start >= end:
				continue
			if b1 & 0x40:  # payload unit start
				if data[start:start + 3] != b"\x00\x00\x01":
					pes_pids[pid] = False
					continue
				pes_pids[pid] = True
				start += 9 + bytearray(data[start + 8:start + 9])[0]
				if start >= end:
					continue
			elif not pes_pids.get(pid):
				continue
			buf = buffers.get(pid)
			if buf is None:
				buf = buffers[pid] = bytearray()
			buf += mv[start:end]
		yield offset, buffers

class NalConverter(object):
	"""Converts an Annex B byte stream to length prefixed NAL units like
	mkvmerge does: dropped NAL types are removed and trailing zero bytes
	are stripped from each NAL unit."""
	def __init__(self, dropped_types, hevc=False, length_size=4):
		self.pending = bytearray()
		self.dropped_types = dropped_types
		self.hevc = hevc
		self.length_size = length_size

	def nal_type(self, nal):
		first = nal[0]
		return (first >> 1) & 0x3F if self.hevc else first & 0x1F

	def feed(self, data):
		"""data must start at a start code on the first call.
		Returns the converted complete NAL units."""
		self.pending += data
		out = bytearray()
		pending = self.pending
		start = pending.find(b"\x00\x00\x01")
		if start == -1:
			return out
		consumed = start
		while True:
			nxt = pending.find(b"\x00\x00\x01", start + 3)
			if nxt == -1:
				break
			end = nxt
			while end > start + 3 and pending[end - 1] == 0:
				end -= 1
			nal = pending[start + 3:end]
			if nal and self.nal_type(nal) not in self.dropped_types:
				out += struct.pack(">I", len(nal))[-self.length_size:]
				out += nal
			start = consumed = nxt
		del pending[:consumed]
		return out

class _TrackMatcher(object):
	"""Locates and extracts one sample track from the demuxed streams."""
	def __init__(self, track):
		self.track = track
		self.signature = bytes(track.signature_bytes)
		codec = getattr(track, "codec", "") or ""
		self.nal_codec = codec in AVC_CODECS + HEVC_CODECS
		self.hevc = codec in HEVC_CODECS
		self.anchor, self.anchor_offset = self._anchor()
		self.pid = None
		self.matched = False
		self.unmatched = None
		self.converter = None
		self.written = 0
		self.match_offset = 0
		# number of signature matches to ignore (known false positives)
		self.skip_matches = getattr(track, "skip_matches", 0)
		# the data starts this many bytes before the signature (< TAIL_SIZE)
		self.signature_offset = getattr(track, "signature_offset", 0)

	def _anchor(self):
		"""Part of the signature stored verbatim in the transport stream."""
		if not self.nal_codec:
			return self.signature, 0
		# longest NAL unit (part) of the length prefixed signature
		best = (b"", 0)
		offset = 0
		while offset + 4 < len(self.signature):
			length = struct.unpack_from(">I", self.signature, offset)[0]
			piece = self.signature[offset + 4:offset + 4 + length]
			if len(piece) > len(best[0]):
				best = (piece, offset + 4)
			offset += 4 + length
		return best

	@property
	def done(self):
		return self.written >= self.track.data_length

	def _write(self, data):
		left = self.track.data_length - self.written
		data = data[:left]
		self.track.track_file.write(data)
		self.written += len(data)

	def reset(self):
		self.pid = None
		self.matched = False
		self.unmatched = None
		self.converter = None
		self.written = 0
		self.track.track_file = tempfile.TemporaryFile()

	def search(self, pid, buf, search_from, chunk_offset):
		"""buf: previous tail + new data of the PID."""
		if len(self.anchor) < 8:
			return
		pos = buf.find(self.anchor, max(0, search_from - len(self.anchor)))
		while pos != -1 and self.pid is None:
			self._start_candidate(pid, buf, pos, chunk_offset)
			pos = buf.find(self.anchor, pos + 1)

	def _start_candidate(self, pid, buf, pos, chunk_offset):
		self.match_offset = chunk_offset
		if not self.nal_codec:
			if pos < self.signature_offset:
				return  # not enough data before it in this PID
			if self.skip_matches:
				self.skip_matches -= 1
				return
			self.pid = pid
			self.matched = True
			self._write(bytes(buf[pos - self.signature_offset:]))
			return
		# start converting at a start code before the first NAL unit of
		# the signature: emulation prevention guarantees that the first
		# start code found is a real NAL unit boundary
		back = max(0, pos - self.anchor_offset - 1024)
		start = buf.find(b"\x00\x00\x01", back)
		if start == -1 or start > pos:
			return
		self.pid = pid
		self.converter = NalConverter(
			HEVC_DROPPED_NALS if self.hevc else AVC_DROPPED_NALS, self.hevc)
		self.unmatched = bytearray()
		self._check_candidate(self.converter.feed(bytes(buf[start:])))

	def _check_candidate(self, converted):
		"""The match is only certain when the converted data has the
		signature: a NAL unit is converted after the next one starts."""
		self.unmatched += converted
		idx = self.unmatched.find(self.signature)
		if idx != -1:
			self.matched = True
			self._write(bytes(self.unmatched[idx:]))
			self.unmatched = None
		elif len(self.unmatched) > len(self.signature) + 2048:
			# false positive: the anchor was not part of the signature
			self.pid = None
			self.converter = None
			self.unmatched = None

	def feed(self, data):
		if self.converter:
			data = self.converter.feed(data)
		if self.matched:
			self._write(bytes(data))
		else:
			self._check_candidate(data)

def extract_tracks(tracks, main_file, archived_file_name="", start=None):
	"""Fills track.track_file of the tracks found in the transport streams
	of main_file. Sets match_offset to the location of the first packets
	in main_file. Returns the tracks.
	start: (transport stream path, offset in it) to only search the
	transport stream from that packet on, or None for all of them."""
	stream = open_main(main_file, archived_file_name)
	try:
		transport_streams = find_transport_streams(stream)
		if start is not None:
			path, offset = start
			transport_streams = [
				(name, size, extents_from(extents, offset))
				for name, size, extents in transport_streams
				if name == path and offset % size == 0]
		matchers = [_TrackMatcher(t) for t in tracks.values()
		            if t.signature_bytes and t.data_length]
		count = 0
		for _name, packet_size, extents in transport_streams:
			for m in matchers:
				if not m.done:
					m.reset()
			tails = {}
			for chunk_offset, buffers in demux(stream, extents, packet_size):
				count += 1
				show_spinner(count)
				for pid, data in buffers.items():
					tail = tails.get(pid, b"")
					buf = None
					for m in matchers:
						if m.done:
							continue
						if m.pid == pid:
							m.feed(data)
						elif m.pid is None:
							if buf is None:
								buf = tail + bytes(data)
							m.search(pid, buf, len(tail), chunk_offset)
					if buf is None:
						buf = tail + bytes(data)
					tails[pid] = buf[-TAIL_SIZE:]
				if all(m.done for m in matchers):
					break
			if all(m.done for m in matchers):
				break
		remove_spinner()
		for m in matchers:
			if m.done:
				m.track.match_offset = max(1, m.match_offset)
			else:
				m.track.match_offset = 0
	finally:
		stream.close()
	return tracks
