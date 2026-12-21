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

"""Remuxed transport stream samples (M2TP block in STREAM SRS files).

Blu-ray samples are often not a byte exact cut of the disc: the cutting
tool rewrites the packet arrival timestamps, continuity counters, PES
headers and packet order, and may patch or drop video data around the cut.
The elementary stream (ES) data of every PID is (almost) unchanged though.

The sample is split in two parts:
 - packet structure: per packet the number of ES payload bytes and all
   other bytes (timestamp, TS header, adaptation field, PES header, tables)
   This is stored compressed in the SRS file.
 - ES data per PID: rebuilt from the main file's ES with a delta:
   copy ranges of the main file ES, for changed data XORed with a patch.
   The SRS file holds no ES bytes of the sample: a patch is worthless
   without the main file.

The delta is computed against the main file while creating the SRS file."""

from __future__ import division

import bz2
import os
import struct
import zlib
import tempfile
from collections import OrderedDict
from zlib import crc32

from rescene.utility import show_spinner, remove_spinner
from resample import bluray

BLOCK_TYPE = b"M2TP"
VERSION = 1

COMPRESSION_NONE = 0
COMPRESSION_ZLIB = 1
COMPRESSION_BZ2 = 2

# delta computation
PROBE_SIZE = 64
SIGNATURE_SIZE = 256
# the signature is taken at most this far into the main ES part: its start
# (HEVC/AVC parameter sets, SEI) can repeat at every key frame
MAX_SIGNATURE_OFFSET = 0x8000
SIGNATURE_STEP = 0x400
# how far around the expected location the main ES is searched to resync
RESYNC_WINDOW = 0x1000000  # 16 MiB

class RemuxError(ValueError):
	pass

# varints ---------------------------------------------------------------------
def write_varint(out, value):
	assert value >= 0
	while True:
		byte = value & 0x7F
		value >>= 7
		if value:
			out.append(byte | 0x80)
		else:
			out.append(byte)
			return

def read_varint(buf, pos):
	shift = 0
	value = 0
	while True:
		byte = buf[pos]
		pos += 1
		value |= (byte & 0x7F) << shift
		if not byte & 0x80:
			return value, pos
		shift += 7

def zigzag(value):
	return (value << 1) if value >= 0 else ((-value << 1) - 1)

def unzigzag(value):
	return (value >> 1) if not value & 1 else -((value + 1) >> 1)

# sample parsing --------------------------------------------------------------
class SampleStructure(object):
	"""The packet structure of a transport stream sample."""
	def __init__(self, packet_size=192):
		self.packet_size = packet_size
		self.es_lengths = bytearray()  # per packet: ES bytes in the payload
		self.headers = bytearray()  # all non ES bytes, packet after packet
		self.pids = OrderedDict()  # pid -> ES length in the sample

def es_payload_start(packet, sync, pes_state, pid):
	"""Offset in the packet where ES data starts, or None if the packet
	carries no ES data. pes_state: pid -> True (PES) / False (other)."""
	b1 = bytearray(packet[sync + 1:sync + 4])
	if len(b1) < 3 or pid == 0x1FFF:
		return None
	flags, _, b3 = b1
	if not b3 & 0x10:  # no payload
		return None
	start = sync + 4
	if b3 & 0x20:  # adaptation field
		start += 1 + bytearray(packet[start:start + 1])[0]
	end = sync + 188
	if start > end:
		return None
	if flags & 0x40:  # payload unit start
		if packet[start:start + 3] != b"\x00\x00\x01" or start + 9 > end:
			pes_state[pid] = False
			return None
		header_end = start + 9 + bytearray(packet[start + 8:start + 9])[0]
		if header_end > end:
			pes_state[pid] = False
			return None
		pes_state[pid] = True
		return header_end
	if pes_state.get(pid, True) is False:
		return None
	return start

def parse_sample(stream, packet_size):
	"""Returns (SampleStructure, {pid: ES bytearray})."""
	sync = packet_size - 188
	structure = SampleStructure(packet_size)
	es = OrderedDict()
	pes_state = {}
	last_pid = None  # of the last packet with ES data
	stream.seek(0)
	leftover = b""
	while True:
		data = stream.read(packet_size * 8192)
		if not data:
			break
		data = leftover + data
		usable = len(data) - len(data) % packet_size
		leftover = data[usable:]
		for o in range(0, usable, packet_size):
			packet = data[o:o + packet_size]
			if bytearray(packet[sync:sync + 1])[0] != 0x47:
				# damaged sample (e.g. a run of zero bytes): the bytes after
				# the leading zero bytes are taken as ES data of the PID of
				# the previous packet with ES data, so no sample bytes are
				# stored
				zeros = len(packet) - len(packet.lstrip(b"\x00"))
				es_length = min(packet_size - zeros, packet_size - sync - 1)
				if last_pid is None:
					es_length = 0
				structure.es_lengths.append(es_length)
				structure.headers += packet[:packet_size - es_length]
				if es_length:
					es[last_pid].extend(packet[packet_size - es_length:])
				continue
			b = bytearray(packet[sync + 1:sync + 3])
			pid = ((b[0] & 0x1F) << 8) | b[1]
			start = es_payload_start(packet, sync, pes_state, pid)
			if start is None or start == packet_size:
				structure.es_lengths.append(0)
				structure.headers += packet
				continue
			structure.es_lengths.append(packet_size - start)
			structure.headers += packet[:start]
			es.setdefault(pid, bytearray()).extend(packet[start:])
			last_pid = pid
	if leftover:
		raise RemuxError("Sample is not a whole number of packets")
	for pid in es:
		structure.pids[pid] = len(es[pid])
	return structure, es

# header column coding --------------------------------------------------------
def encode_headers(structure):
	"""Transforms the packet headers for better compression:
	arrival time stamps as differences and continuity counters as the
	difference with the expected value."""
	sync = structure.packet_size - 188
	lengths = structure.es_lengths
	headers = structure.headers
	ats_column = bytearray()
	rest = bytearray()
	last_cc = {}
	previous_ats = 0
	pos = 0
	for es_length in lengths:
		size = structure.packet_size - es_length
		header = bytearray(headers[pos:pos + size])
		pos += size
		if sync:
			(ats,) = struct.unpack(">I", bytes(header[:4]))
			ats_column += struct.pack("<I", (ats - previous_ats) & 0xFFFFFFFF)
			previous_ats = ats
		if len(header) >= sync + 4 and header[sync] == 0x47:
			pid = ((header[sync + 1] & 0x1F) << 8) | header[sync + 2]
			cc = header[sync + 3] & 0x0F
			expected = (last_cc.get(pid, -1) + 1) & 0x0F
			last_cc[pid] = cc
			header[sync + 3] = (header[sync + 3] & 0xF0) | (cc ^ expected)
		rest += header[sync:]
	return bytes(lengths) + bytes(ats_column) + bytes(rest)

def decode_headers(data, packet_count, packet_size):
	"""Yields (header bytes, ES length) for each packet."""
	sync = packet_size - 188
	lengths = bytearray(data[:packet_count])
	ats_pos = packet_count
	rest_pos = ats_pos + packet_count * (4 if sync else 0)
	last_cc = {}
	ats = 0
	for i in range(packet_count):
		es_length = lengths[i]
		size = packet_size - es_length - sync
		header = bytearray()
		if sync:
			(delta,) = struct.unpack_from("<I", data, ats_pos + i * 4)
			ats = (ats + delta) & 0xFFFFFFFF
			header += struct.pack(">I", ats)
		ts = bytearray(data[rest_pos:rest_pos + size])
		rest_pos += size
		if len(ts) >= 4 and ts[0] == 0x47:
			pid = ((ts[1] & 0x1F) << 8) | ts[2]
			expected = (last_cc.get(pid, -1) + 1) & 0x0F
			cc = (ts[3] & 0x0F) ^ expected
			last_cc[pid] = cc
			ts[3] = (ts[3] & 0xF0) | cc
		header += ts
		yield bytes(header), es_length

# delta -----------------------------------------------------------------------
def _common_prefix(a, apos, b, bpos, limit=None):
	n = min(len(a) - apos, len(b) - bpos)
	if limit is not None:
		n = min(n, limit)
	step = 4096
	done = 0
	while done < n:
		size = min(step, n - done)
		if a[apos + done:apos + done + size] == b[bpos + done:bpos + done + size]:
			done += size
			step = min(step * 2, 1 << 20)
		elif size > 1:
			step = max(1, size // 2)
		else:
			break
	return done

def _common_suffix(a, aend, b, bend, limit):
	n = 0
	while n < limit and aend - n > 0 and bend - n > 0 and \
	      a[aend - n - 1] == b[bend - n - 1]:
		n += 1
	return n

def _probe_offsets():
	offsets = list(range(1, 32))
	step = 32
	while step < (1 << 24):
		offsets.append(step)
		offsets.append(step + step // 2)
		step *= 2
	return offsets

PROBE_OFFSETS = _probe_offsets()

def compute_delta(sample, main, main_hint=0):
	"""Describes sample (bytes) as copies of main (bytes) and literals.
	Returns (main_start, main_end, ops) where ops is a list of
	(literal bytes, main offset relative to main_start, copy length)."""
	ops_abs = []
	si = 0
	di = None
	literal_start = 0
	while si < len(sample):
		if di is not None:
			n = _common_prefix(sample, si, main, di)
			if n >= PROBE_SIZE or (n and si + n == len(sample)):
				ops_abs.append((sample[literal_start:si], di, n))
				si += n
				di += n
				literal_start = si
				continue
		# resynchronize: find later sample data in main
		found = None
		for skip in [0] + PROBE_OFFSETS:
			probe_pos = si + skip
			if probe_pos + PROBE_SIZE > len(sample):
				break
			probe = sample[probe_pos:probe_pos + PROBE_SIZE]
			if di is None:
				lo, hi = 0, len(main)
				if main_hint:
					lo = max(0, main_hint - RESYNC_WINDOW)
			else:
				lo = max(0, di - RESYNC_WINDOW)
				hi = min(len(main), di + RESYNC_WINDOW + skip)
				# prefer data close by and ahead: changed bytes and
				# dropped frames are the common cases
				pos = main.find(probe, di, min(hi, di + 0x10000 + skip))
				if pos == -1:
					pos = main.find(probe, di, hi)
				if pos == -1:
					pos = main.find(probe, lo, hi)
				if pos != -1:
					found = (probe_pos, pos)
					break
				continue
			pos = main.find(probe, lo, hi)
			if pos == -1 and lo:
				pos = main.find(probe)
			if pos != -1:
				found = (probe_pos, pos)
				break
		if found is None:
			# rest of the sample is literal data
			si = len(sample)
			break
		probe_pos, pos = found
		# extend the match backwards into the unmatched sample data
		back = _common_suffix(sample, probe_pos, main, pos,
		                      probe_pos - si)
		si = probe_pos - back
		di = pos - back
		# the copy is added in the next iteration (match >= PROBE_SIZE)
		n = _common_prefix(sample, si, main, di)
		ops_abs.append((sample[literal_start:si], di, n))
		si += n
		di += n
		literal_start = si
	trailing = sample[literal_start:]
	if trailing:
		ops_abs.append((trailing, ops_abs[-1][1] + ops_abs[-1][2]
		                if ops_abs else 0, 0))
	copies = [(d, n) for _, d, n in ops_abs if n]
	if not copies:
		return 0, 0, [(bytes(sample), 0, 0)]
	start = min(d for d, _ in copies)
	end = max(d + n for d, n in copies)
	ops = [(bytes(lit), d - start if n else 0, n) for lit, d, n in ops_abs]
	return start, end, ops

def xor_bytes(a, b):
	"""a XOR b, both the same length"""
	return (int.from_bytes(a, "little") ^
	        int.from_bytes(b, "little")).to_bytes(len(a), "little")

def patch_ops(sample, window, start, ops, hint=0):
	"""Turns compute_delta() ops with literals into ops without sample
	bytes: changed data is a patch XORed with main bytes next to it.
	Returns (main_start, main_end, [(main offset, length, patch or None)])
	with offsets relative to main_start."""
	result = []
	previous_end = None
	for literal, offset, length in ops:
		if literal:
			size = len(literal)
			if len(window) < size:
				raise RemuxError("Not enough main file data")
			if previous_end is not None:
				base = previous_end  # changed data after a copy
			elif length:
				base = start + offset - size  # before the first copy
			else:
				base = hint
			base = min(max(base, 0), len(window) - size)
			result.append((base, size,
			               xor_bytes(literal, window[base:base + size])))
		if length:
			result.append((start + offset, length, None))
			previous_end = start + offset + length
	main_start = min(o for o, _, _ in result)
	main_end = max(o + n for o, n, _ in result)
	return main_start, main_end, [(o - main_start, n, patch)
	                              for o, n, patch in result]

def changed_size(ops):
	"""Number of changed bytes: non zero patch bytes."""
	return sum(len(patch) - patch.count(0)
	           for _, _, patch in ops if patch)

def apply_delta(main_part, ops):
	out = bytearray()
	for offset, length, patch in ops:
		data = bytes(main_part[offset:offset + length])
		out += xor_bytes(data, patch) if patch else data
	return out

def serialize_ops(ops):
	out = bytearray()
	write_varint(out, len(ops))
	previous_end = 0
	for offset, length, patch in ops:
		write_varint(out, 1 if patch else 0)
		write_varint(out, zigzag(offset - previous_end))
		write_varint(out, length)
		if patch:
			out += patch
		previous_end = offset + length
	return bytes(out)

def deserialize_ops(buf, pos):
	count, pos = read_varint(buf, pos)
	ops = []
	previous_end = 0
	for _ in range(count):
		kind, pos = read_varint(buf, pos)
		value, pos = read_varint(buf, pos)
		offset = unzigzag(value) + previous_end
		length, pos = read_varint(buf, pos)
		patch = None
		if kind == 1:
			patch = bytes(buf[pos:pos + length])
			pos += length
		elif kind != 0:
			raise RemuxError("Damaged M2TP block")
		ops.append((offset, length, patch))
		previous_end = offset + length
	return ops, pos

# main file ES ----------------------------------------------------------------
BEFORE_MARGIN = 0x1000000  # 16 MiB
MIN_AFTER_MARGIN = 0x1000000
# stop when this much main file data has been demuxed after the largest
# sample PID was found, in units of the sample size (plus 64 MiB): sparse
# streams (subtitles) never get the after margin and PIDs that are not
# in the main file are never found
SCAN_AFTER_FACTOR = 2
SCAN_AFTER_EXTRA = 0x4000000
# the position hint starts this many demux chunks before the chunk with
# the start of the main ES part: the PES it is in can start earlier
HINT_BACK_CHUNKS = 2

def _anchors(es_length):
	offsets = []
	for offset in (min(es_length // 2, 0x100000), min(es_length // 4, 0x40000),
	               es_length // 2, es_length // 8, 0):
		if offset + SIGNATURE_SIZE <= es_length and offset not in offsets:
			offsets.append(offset)
	return offsets

# raw search: probes are short pieces of the sample ES that lie in the
# middle of a TS packet payload. In the main file they are usually in one
# packet too, so they can be found in the raw bytes without demuxing.
# Every large PID gets probes: the start of the audio of a sample can be
# far before the start of its video in the main file.
PROBE_COUNT = 3  # per PID
PROBE_PIDS = 6
PROBE_MIN_ES = 0x100000  # PIDs with less sample ES get no probes
RAW_PROBE_SIZE = 32
PROBE_SPACING = 0x80000  # sample bytes between probes of a PID
RAW_CHUNK = 0x1000000
# demuxing starts this far before the raw hit: 2x the sample data before
# the probe plus some
RAW_BACK_FACTOR = 2
RAW_BACK_EXTRA = 0x4000000

def probe_pids(es_lengths):
	"""The PIDs to take probes from: {pid: sample ES length}"""
	pids = [p for p in sorted(es_lengths, key=lambda p: -es_lengths[p])
	        if es_lengths[p] >= PROBE_MIN_ES]
	return pids[:PROBE_PIDS]

def sample_probes(sample_file, packet_size, pids):
	"""[(offset in sample, bytes)] of payload only packets of pids."""
	sync = packet_size - 188
	probes = []
	todo = dict((pid, 0) for pid in pids)  # pid -> next sample offset
	counts = dict((pid, 0) for pid in pids)
	with open(sample_file, "rb") as sample:
		offset = 0
		while todo:
			data = sample.read(packet_size * 8192)
			if not data:
				break
			for o in range(0, len(data) - packet_size + 1, packet_size):
				packet = bytearray(data[o:o + packet_size])
				if packet[sync] != 0x47:
					continue
				pid = ((packet[sync + 1] & 0x1F) << 8) | packet[sync + 2]
				# no payload unit start, payload without adaptation field
				if (pid not in todo or offset + o < todo[pid] or
				    packet[sync + 1] & 0x40 or
				    packet[sync + 3] & 0x30 != 0x10):
					continue
				middle = sync + 4 + (184 - RAW_PROBE_SIZE) // 2
				probe = bytes(packet[middle:middle + RAW_PROBE_SIZE])
				if len(set(bytearray(probe))) < 8:
					continue  # stuffing or other repeating data
				probes.append((offset + o, probe))
				counts[pid] += 1
				todo[pid] = offset + o + PROBE_SPACING
				if counts[pid] == PROBE_COUNT:
					del todo[pid]
					if not todo:
						break
			offset += len(data)
	return probes

def raw_search(stream, transport_streams, probes):
	"""Finds the first probe in the raw transport streams. Returns
	(transport stream path, offset of the hit in it, offset of the probe
	in the sample) or None."""
	if not probes:
		return None
	count = 0
	for name, _size, extents in transport_streams:
		tail = b""
		tail_offset = 0
		for file_offset, data in bluray._read_extents(stream, extents,
		                                              RAW_CHUNK):
			count += 1
			show_spinner(count)
			if tail and file_offset != tail_offset + len(tail):
				tail = b""  # not contiguous in the main file
			buf = tail + data
			hit = None
			for sample_offset, probe in probes:
				pos = buf.find(probe)
				if pos != -1 and (hit is None or pos < hit[0]):
					hit = (pos, sample_offset)
			if hit:
				physical = file_offset - len(tail) + hit[0]
				return (name, bluray.logical_offset(extents, physical),
				        hit[1])
			tail = buf[-(RAW_PROBE_SIZE - 1):]
			tail_offset = file_offset + len(data) - len(tail)
	return None

def collect_main_es(main_file, archived_file_name, sample_es, probes=None):
	"""Collects the part of the main file ES of each PID that is around
	the sample ES. Returns ({pid: (main ES window, sample start hint)},
	{pid: Position of the window start}).

	The sample PIDs can be renumbered (e.g. Dolby Vision enhancement layer
	0x1015 -> 0x1012, subtitles 0x12A0 -> 0x1200): the ES of a sample PID
	is searched in all main PIDs, the same PID first.

	probes: sample_probes() of the largest PID. When one is found in the
	raw main file, only the transport stream around it is demuxed."""
	stream = bluray.open_main(main_file, archived_file_name)
	result = {}
	positions = {}
	try:
		transport_streams = bluray.find_transport_streams(stream)
		if not transport_streams:
			raise RemuxError("No transport stream found in main file")
		anchors = {}
		keeps = {}
		for pid, data in sample_es.items():
			anchors[pid] = [(o, bytes(data[o:o + SIGNATURE_SIZE]))
			                for o in _anchors(len(data))]
			keeps[pid] = (max([o for o, _ in anchors[pid]] or [0]) +
			              SIGNATURE_SIZE + BEFORE_MARGIN)
		largest = max(sample_es, key=lambda p: len(sample_es[p]))
		scan_after = (SCAN_AFTER_FACTOR *
		              sum(len(d) for d in sample_es.values()) +
		              SCAN_AFTER_EXTRA)
		count = [0]

		def collect(name, packet_size, extents, start=0):
			"""Demuxes one transport stream from offset start on."""
			chunk_size = packet_size * bluray.DEMUX_PACKETS
			scanned = 0
			stop_at = None
			main_buffers = {}  # main pid -> its recent ES (search window)
			bound = {}  # sample pid -> main pid
			buffers = {}  # sample pid -> main ES from before its start
			found = {}
			ends = {}
			# positions: ES bytes of each main pid before each chunk
			es_pos = {}
			marks = []  # (offset of chunk in the transport stream, es_pos)
			main_base = {}  # main pid -> ES offset of main_buffers[pid]
			base = {}  # sample pid -> ES offset of buffers[pid]

			def finish(spid, end=None):
				start = max(0, found[spid] - BEFORE_MARGIN)
				result[spid] = (bytes(buffers[spid][start:end]),
				                found[spid] - start)
				positions[spid] = Position(name, bound[spid],
				                           base[spid] + start, marks)
				del buffers[spid]

			def check_end(spid):
				if len(buffers[spid]) >= ends[spid]:
					finish(spid, ends[spid])

			for file_offset, chunk in bluray.demux(
					stream, bluray.extents_from(extents, start),
					packet_size):
				count[0] += 1
				scanned += chunk_size
				show_spinner(count[0])
				marks.append((bluray.logical_offset(extents, file_offset),
				              dict(es_pos)))
				for mpid, data in chunk.items():
					es_pos[mpid] = es_pos.get(mpid, 0) + len(data)
					for spid, bpid in bound.items():
						if bpid == mpid and spid not in result:
							buffers[spid] += data
							check_end(spid)
					unbound = [p for p in anchors if p not in bound]
					if not unbound:
						continue
					buf = main_buffers.setdefault(mpid, bytearray())
					old = len(buf)
					buf += data
					unbound.sort(key=lambda p: p != mpid)
					for spid in unbound:
						for offset, anchor in anchors[spid]:
							pos = buf.find(anchor,
							               max(0, old - len(anchor) + 1))
							if pos != -1:
								length = len(sample_es[spid])
								bound[spid] = mpid
								buffers[spid] = bytearray(buf)
								base[spid] = main_base.get(mpid, 0)
								found[spid] = pos - offset
								# sparse PIDs (subtitles) get the whole
								# margin: samples can skip some of their
								# data. stop_at limits the demuxing.
								ends[spid] = pos - offset + length + max(
									length // 4, MIN_AFTER_MARGIN)
								if spid == largest:
									stop_at = scanned + scan_after
								check_end(spid)
								break
					unbound = [p for p in anchors if p not in bound]
					if not unbound:
						main_buffers.clear()
						continue
					keep = max(keeps[p] for p in unbound)
					if len(buf) > keep:
						main_base[mpid] = (main_base.get(mpid, 0) +
						                   len(buf) - keep)
						del buf[:len(buf) - keep]
				if len(result) == len(anchors):
					break
				if stop_at is not None and scanned >= stop_at:
					break
			# end of this transport stream: use what was collected
			for pid in found:
				if pid not in result:
					finish(pid)

		hit = raw_search(stream, transport_streams, probes)
		if hit:
			path, offset, sample_offset = hit
			for name, packet_size, extents in transport_streams:
				if name == path:
					start = max(0, offset - RAW_BACK_FACTOR * sample_offset -
					            RAW_BACK_EXTRA)
					collect(name, packet_size, extents,
					        start - start % packet_size)
					break
			if largest not in result:
				# a false hit: search everything
				result.clear()
				positions.clear()
		if largest not in result:
			for name, packet_size, extents in transport_streams:
				collect(name, packet_size, extents)
				if len(result) == len(anchors):
					break
		remove_spinner()
	finally:
		stream.close()
	return result, positions

class Position(object):
	"""Where a collected main ES window starts."""
	def __init__(self, path, main_pid, es_offset, marks):
		self.path = path  # transport stream in the main file
		self.main_pid = main_pid
		self.es_offset = es_offset  # in the ES of main_pid
		self.marks = marks

	def chunk_offset(self, es_offset):
		"""Offset in the transport stream of a demux chunk a bit before
		the one with ES byte es_offset (relative to the window start)."""
		target = self.es_offset + es_offset
		index = 0
		for i, (_, before) in enumerate(self.marks):
			if before.get(self.main_pid, 0) > target:
				break
			index = i
		return self.marks[max(0, index - HINT_BACK_CHUNKS)][0]

def position_hint(positions, spans, largest):
	"""(transport stream path, offset) to start searching from: the
	earliest chunk of the PIDs in the transport stream of the largest
	PID. spans: {pid: start of the main ES part in its window}"""
	if largest not in positions:
		return None
	path = positions[largest].path
	offsets = [positions[pid].chunk_offset(start)
	           for pid, start in spans.items()
	           if pid in positions and positions[pid].path == path]
	return (path, min(offsets))

def find_cut(main_file, archived_file_name, hint, signature, length):
	"""Looks for a sample that is a byte exact cut of the main file: its
	first bytes (signature) in the raw transport stream of the hint, at most
	length bytes from the hint on. Returns the offset in the main file
	or -1. The whole main file is not searched: slow and not needed."""
	if not hint or not signature:
		return -1
	path, offset = hint
	stream = bluray.open_main(main_file, archived_file_name)
	try:
		for name, _size, extents in bluray.find_transport_streams(stream):
			if name != path:
				continue
			tail = b""
			tail_offset = 0
			for file_offset, data in bluray._read_extents(
					stream, bluray.extents_from(extents, offset), 0x400000):
				if tail and file_offset != tail_offset + len(tail):
					tail = b""  # not contiguous in the main file
				buf = tail + data
				pos = buf.find(signature)
				if pos != -1:
					return file_offset - len(tail) + pos
				tail = buf[-(len(signature) - 1):]
				tail_offset = file_offset + len(data) - len(tail)
				length -= len(data)
				if length <= 0:
					break
			break
	finally:
		stream.close()
	return -1

def unique_signature_offset(window, start, end):
	"""Offset in window[start:end] of a signature that occurs only once in
	the collected main ES around it, or 0."""
	last = min(end - start - SIGNATURE_SIZE, MAX_SIGNATURE_OFFSET)
	for offset in range(0, last + 1, SIGNATURE_STEP):
		signature = window[start + offset:start + offset + SIGNATURE_SIZE]
		first = window.find(signature)
		if (first == start + offset and
		    window.find(signature, first + 1) == -1):
			return offset
	return 0

# SRS block -------------------------------------------------------------------
class PidData(object):
	def __init__(self, pid=0, es_length=0, main_length=0, main_crc=0,
	             signature=b"", ops=None, signature_offset=0):
		self.pid = pid
		self.es_length = es_length
		self.main_length = main_length
		self.main_crc = main_crc
		self.signature = signature
		self.signature_offset = signature_offset
		self.ops = ops or []
		self.es_file = None

	@property
	def changed_size(self):
		return changed_size(self.ops)

class RemuxData(object):
	"""Contents of the M2TP block."""
	def __init__(self):
		self.packet_size = 192
		self.packet_count = 0
		self.header_data = b""
		self.pids = OrderedDict()
		# (transport stream path, offset): where rebuilding starts to
		# search the main file
		self.hint = None

	# creation ----------------------------------------------------------------
	@classmethod
	def create(cls, sample_file, main_file, archived_file_name=""):
		with open(sample_file, "rb") as sample:
			packet_size = bluray._packet_size(sample.read(192 * 3 + 4))
			if not packet_size:
				raise RemuxError("Sample is not a transport stream")
			structure, sample_es = parse_sample(sample, packet_size)
		remux = cls()
		remux.packet_size = packet_size
		remux.packet_count = len(structure.es_lengths)
		remux.header_data = encode_headers(structure)

		probes = sample_probes(sample_file, packet_size,
		                       probe_pids(structure.pids))
		main_es, positions = collect_main_es(main_file, archived_file_name,
		                                     sample_es, probes)
		spans = {}
		for pid, es in sample_es.items():
			es = bytes(es)
			if pid not in main_es:
				raise RemuxError("The data of PID %d is not in the main "
				                 "file" % pid)
			window, hint = main_es[pid]
			start, end, ops = compute_delta(es, window, hint)
			copied = sum(n for _, _, n in ops)
			if copied < len(es) - copied:
				# mostly changed (e.g. rewritten subtitles): the few copied
				# bytes can match main data far away, which would move the
				# position hint. Patch the main data at the sample position.
				start, ops = 0, [(es, 0, 0)]
			start, end, ops = patch_ops(es, window, start, ops, hint)
			span = window[start:end]
			if span:
				spans[pid] = start
			offset = unique_signature_offset(window, start, end)
			remux.pids[pid] = PidData(
				pid, len(es), len(span), crc32(span) & 0xFFFFFFFF,
				span[offset:offset + SIGNATURE_SIZE], ops, offset)
		if spans:
			largest = max(spans, key=lambda p: remux.pids[p].main_length)
			remux.hint = position_hint(positions, spans, largest)
		return remux

	# (de)serialization -------------------------------------------------------
	def serialize(self):
		hint = b""
		if self.hint:
			path, offset = self.hint
			hint = struct.pack("<Q", offset) + path.encode("utf-8")
		table = bytearray(struct.pack("<H", len(hint)) + hint)
		table += struct.pack("<H", len(self.pids))
		for p in self.pids.values():
			ops = serialize_ops(p.ops)
			table += struct.pack("<HQQIIH", p.pid, p.es_length,
			                     p.main_length, p.main_crc,
			                     p.signature_offset, len(p.signature))
			table += p.signature
			table += struct.pack("<I", len(ops))
			table += ops
		payload = bz2.compress(bytes(table) + self.header_data, 9)
		body = struct.pack("<BBHII", VERSION, COMPRESSION_BZ2,
		                   self.packet_size, self.packet_count,
		                   len(self.header_data))
		body += payload
		return BLOCK_TYPE + struct.pack("<I", 8 + len(body)) + body

	@classmethod
	def parse(cls, body):
		"""body: block contents without the 8 byte block header"""
		(version, compression, packet_size, packet_count,
		 header_length) = struct.unpack_from("<BBHII", body, 0)
		if version != VERSION:
			raise RemuxError("Unsupported M2TP block version %d. "
			                 "Upgrade pyReScene." % version)
		payload = body[12:]
		if compression == COMPRESSION_BZ2:
			payload = bz2.decompress(payload)
		elif compression == COMPRESSION_ZLIB:
			payload = zlib.decompress(payload)
		elif compression != COMPRESSION_NONE:
			raise RemuxError("Unknown M2TP compression %d" % compression)
		remux = cls()
		remux.packet_size = packet_size
		remux.packet_count = packet_count
		(hint_length,) = struct.unpack_from("<H", payload, 0)
		pos = 2
		if hint_length:
			(offset,) = struct.unpack_from("<Q", payload, pos)
			path = payload[pos + 8:pos + hint_length].decode("utf-8")
			remux.hint = (path, offset)
			pos += hint_length
		(count,) = struct.unpack_from("<H", payload, pos)
		pos += 2
		for _ in range(count):
			(pid, es_length, main_length, main_crc, sig_offset,
			 sig_length) = struct.unpack_from("<HQQIIH", payload, pos)
			pos += 28
			signature = payload[pos:pos + sig_length]
			pos += sig_length
			(ops_length,) = struct.unpack_from("<I", payload, pos)
			pos += 4
			ops, _ = deserialize_ops(bytearray(payload[pos:pos + ops_length]),
			                         0)
			pos += ops_length
			if sig_offset > MAX_SIGNATURE_OFFSET:
				raise RemuxError("Damaged M2TP block")
			remux.pids[pid] = PidData(pid, es_length, main_length, main_crc,
			                          signature, ops, sig_offset)
		remux.header_data = payload[pos:]
		if len(remux.header_data) != header_length:
			raise RemuxError("Damaged M2TP block")
		return remux

	# reconstruction ----------------------------------------------------------
	def extract(self, main_file, archived_file_name=""):
		"""Recreates the sample ES of all PIDs from the main file."""
		from resample.main import TrackData
		tracks = {}
		for p in self.pids.values():
			if not p.main_length:
				continue
			track = TrackData()
			track.track_number = p.pid
			track.data_length = p.main_length
			track.signature_bytes = p.signature
			track.signature_offset = p.signature_offset
			track.codec = ""
			track.track_file = None
			track.skip_matches = 0
			tracks[p.pid] = track

		todo = dict(tracks)
		if self.hint:
			# start at the stored position: no need to search the disc
			bluray.extract_tracks(todo, main_file, archived_file_name,
			                      self.hint)
			for pid, track in list(todo.items()):
				if track.match_offset and self._crc_matches(pid, track):
					del todo[pid]
				else:
					if track.track_file:
						track.track_file.close()
					track.track_file = None
					track.match_offset = 0

		# a signature can occur more than once in the main ES: the CRC tells
		for _attempt in range(4):
			if not todo:
				break
			bluray.extract_tracks(todo, main_file, archived_file_name)
			for pid, track in list(todo.items()):
				if not track.match_offset:
					raise RemuxError("Unable to locate the data of PID %d "
					                 "in the main file." % pid)
				if self._crc_matches(pid, track):
					del todo[pid]
				else:
					track.track_file.close()
					track.track_file = None
					track.skip_matches += 1
		if todo:
			raise RemuxError("Data of PID(s) %s in the main file does not "
			                 "match." % ", ".join(str(p) for p in todo))

		for p in self.pids.values():
			out = tempfile.TemporaryFile()
			main_part = tracks[p.pid].track_file if p.pid in tracks else None
			for offset, length, patch in p.ops:
				main_part.seek(offset)
				done = 0
				while done < length:
					data = main_part.read(min(length - done, 0x100000))
					if not data:
						raise RemuxError("Main file data too short")
					if patch:
						data = xor_bytes(data, patch[done:done + len(data)])
					out.write(data)
					done += len(data)
			if main_part:
				main_part.close()
			if out.tell() != p.es_length:
				raise RemuxError("Wrong amount of data for PID %d" % p.pid)
			out.seek(0)
			p.es_file = out

	def _crc_matches(self, pid, track):
		track.track_file.seek(0)
		crc = 0
		while True:
			data = track.track_file.read(0x100000)
			if not data:
				break
			crc = crc32(data, crc)
		return crc & 0xFFFFFFFF == self.pids[pid].main_crc

	def rebuild(self, out_file):
		"""Interleaves the packet structure with the extracted ES.
		Returns the CRC32 of the rebuilt sample."""
		crc = 0
		pending = bytearray()
		sync = self.packet_size - 188
		last_pid = None
		with open(out_file, "wb") as out:
			for i, (header, es_length) in enumerate(decode_headers(
					self.header_data, self.packet_count, self.packet_size)):
				pending += header
				if es_length:
					if bytearray(header[sync:sync + 1]) == b"\x47":
						b = bytearray(header[sync + 1:sync + 3])
						pid = ((b[0] & 0x1F) << 8) | b[1]
					else:
						pid = last_pid  # damaged packet
					last_pid = pid
					data = self.pids[pid].es_file.read(es_length)
					if len(data) != es_length:
						raise RemuxError("Not enough data for PID %d" % pid)
					pending += data
				if len(pending) >= 0x100000:
					crc = crc32(bytes(pending), crc)
					out.write(pending)
					del pending[:]
					if i % 8192 == 0:
						show_spinner(i // 8192)
			crc = crc32(bytes(pending), crc)
			out.write(pending)
		remove_spinner()
		for p in self.pids.values():
			if p.es_file:
				p.es_file.close()
				p.es_file = None
		return crc & 0xFFFFFFFF
