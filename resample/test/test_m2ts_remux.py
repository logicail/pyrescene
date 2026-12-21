#!/usr/bin/env python
# -*- coding: utf-8 -*-

import bz2
import io
import os
import random
import struct
import tempfile
import unittest
from zlib import crc32

from resample import bluray
from resample import m2ts_remux as mr
from resample.test.test_bluray import ts_packets, random_nal_body

class TestCoding(unittest.TestCase):
	def test_varint(self):
		for value in (0, 1, 127, 128, 300, 2 ** 40):
			out = bytearray()
			mr.write_varint(out, value)
			self.assertEqual((value, len(out)), mr.read_varint(out, 0))

	def test_zigzag(self):
		for value in (0, 1, -1, 5, -300, 2 ** 33, -(2 ** 33)):
			self.assertEqual(value, mr.unzigzag(mr.zigzag(value)))

	def test_delta(self):
		rnd = random.Random(3)
		main = random_nal_body(rnd, 200000)
		# skip some main data, patch bytes, insert bytes
		sample = (main[1000:50000] + b"\x01\x02\x03" + main[50003:90000] +
		          b"inserted" + main[90000:150000] + main[160000:190000])
		start, end, ops = mr.compute_delta(sample, main, 1000)
		self.assertTrue(sum(len(l) for l, _, _ in ops) <= 11)
		start, end, ops = mr.patch_ops(sample, main, start, ops, 1000)
		self.assertEqual(sample, mr.apply_delta(main[start:end], ops))
		# no sample bytes: only patches against the main data
		self.assertTrue(mr.changed_size(ops) <= 11)
		self.assertFalse(any(patch and b"inserted" in patch
		                     for _, _, patch in ops))
		ops2, _ = mr.deserialize_ops(bytearray(mr.serialize_ops(ops)), 0)
		self.assertEqual(ops, ops2)

	def test_xor_bytes(self):
		self.assertEqual(b"\x00\x03\xff", mr.xor_bytes(b"\x01\x02\x0f",
		                                             b"\x01\x01\xf0"))
		self.assertEqual(b"", mr.xor_bytes(b"", b""))

def make_main_and_sample(rnd, video_pid=0x1011, audio_pid=0x1100,
                         frame_header=b"", audio_lead=0):
	"""A main M2TS and a sample that was remuxed from it. The sample
	can use other PIDs than the main file. frame_header starts every
	video frame (like parameter sets repeated at each key frame).
	audio_lead: the audio of a frame is that many frames earlier in the
	main file than its video."""
	video = []
	audio = []
	for i in range(60):
		video.append(frame_header +
		             b"\x00\x00\x00\x01\x09\x10\x00\x00\x00\x01\x65" +
		             random_nal_body(rnd, rnd.randint(500, 4000)))
		audio.append(b"\x0b\x77" + random_nal_body(rnd, 600))
	main = []
	for i in range(-audio_lead, 60):
		if i >= 0:
			main += ts_packets(0x1011, video[i])
		if i + audio_lead < 60:
			main += ts_packets(0x1100, audio[i + audio_lead], 0xBD)

	# sample: frames 20-44, frame 21 dropped, frame 22 patched,
	# different PES header, packet order, timestamps and counters
	sample_video = [video[i] for i in range(20, 45) if i != 21]
	sample_video[1] = sample_video[1][:6] + b"\x30" + sample_video[1][7:]
	packets = []
	for i, frame in enumerate(sample_video):
		packets += ts_packets(audio_pid, audio[20 + i], 0xBD)
		packets += ts_packets(video_pid, b"\xAA" + frame)
	sample = bytearray()
	ats = 0x12345
	counters = {}
	for packet in packets:
		packet = bytearray(packet)
		pid = ((packet[5] & 0x1F) << 8) | packet[6]
		cc = counters.get(pid, 7)
		counters[pid] = (cc + 1) & 0xF
		packet[7] = (packet[7] & 0xF0) | cc
		packet[0:4] = struct.pack(">I", ats)
		ats += rnd.randint(700, 900)
		sample += packet
	# a table packet: stored as is
	pat = bytearray(b"\x00\x00\x00\x00\x47\x40\x00\x10\x00\x00\xb0\x0d")
	pat += b"\xff" * (192 - len(pat))
	return b"".join(main), bytes(pat + sample)

class TestRemux(unittest.TestCase):
	def test_create_and_rebuild(self):
		self._create_and_rebuild(make_main_and_sample(random.Random(4)))

	def test_renumbered_pids(self):
		# the sample tool renumbers PIDs, e.g. Dolby Vision EL 0x1015 ->
		# 0x1012 and subtitles 0x12A0 -> 0x1200
		self._create_and_rebuild(make_main_and_sample(
			random.Random(5), video_pid=0x1012, audio_pid=0x1200))

	def test_repeated_frame_start(self):
		# the main ES part starts with data that is in every frame: the
		# signature must be taken further in. A small collection window
		# makes the main ES part start after several earlier frames, like
		# a sample from the middle of a disc.
		rnd = random.Random(7)
		header = b"\x00\x00\x00\x01\x40" + random_nal_body(rnd, 300)
		before_margin = mr.BEFORE_MARGIN
		mr.BEFORE_MARGIN = 0x4000
		try:
			self._create_and_rebuild(make_main_and_sample(
				rnd, frame_header=header))
		finally:
			mr.BEFORE_MARGIN = before_margin

	def test_position_hint(self):
		# small demux chunks: the main part is not in the first one
		chunk = bluray.DEMUX_PACKETS
		bluray.DEMUX_PACKETS = 16
		extract_tracks = bluray.extract_tracks
		starts = []
		def counting(*args, **kwargs):
			starts.append(args[3] if len(args) > 3 else None)
			return extract_tracks(*args, **kwargs)
		bluray.extract_tracks = counting
		try:
			main_and_sample = make_main_and_sample(random.Random(8))
			remux = self._create_and_rebuild(main_and_sample)
			path, offset = remux.hint
			self.assertEqual("", path)
			self.assertEqual(0, offset % 192)
			self.assertTrue(offset > 0, offset)
			# found at the hint: no search of the whole main file
			self.assertEqual([remux.hint], starts)

			# a wrong hint: rebuilding falls back to searching everything
			remux.hint = ("", len(main_and_sample[0]) - 192 * 4)
			self._create_and_rebuild(main_and_sample, remux)
			remux.hint = ("/BDMV/STREAM/00001.m2ts", 0)
			self._create_and_rebuild(main_and_sample, remux)
			self.assertEqual(5, len(starts))
		finally:
			bluray.DEMUX_PACKETS = chunk
			bluray.extract_tracks = extract_tracks

	def test_find_cut(self):
		# only a byte exact cut is found, near the position hint
		main, remuxed = make_main_and_sample(random.Random(9))
		cut_start = 192 * 40
		cut = main[cut_start:cut_start + 192 * 60]
		files = []
		try:
			for data in (main, cut, remuxed):
				fd, path = tempfile.mkstemp(suffix=".m2ts")
				with os.fdopen(fd, "wb") as f:
					f.write(data)
				files.append(path)
			main_path, cut_path, remuxed_path = files

			remux = mr.RemuxData.create(cut_path, main_path)
			self.assertEqual(cut_start, mr.find_cut(
				main_path, "", remux.hint, cut[:256], len(main)))
			self.assertEqual(-1, mr.find_cut(
				main_path, "", None, cut[:256], len(main)))

			remux = mr.RemuxData.create(remuxed_path, main_path)
			self.assertEqual(-1, mr.find_cut(
				main_path, "", remux.hint, remuxed[:256], len(main)))
		finally:
			for path in files:
				os.unlink(path)

	def test_raw_search(self):
		main, sample = make_main_and_sample(random.Random(10))
		fd, sample_path = tempfile.mkstemp(suffix=".m2ts")
		with os.fdopen(fd, "wb") as f:
			f.write(sample)
		try:
			probes = mr.sample_probes(sample_path, 192, [0x1011, 0x1100])
		finally:
			os.unlink(sample_path)
		self.assertTrue(probes)
		for sample_offset, probe in probes:
			self.assertEqual(probe, sample[sample_offset + 84:
			                               sample_offset + 116])
		stream = io.BytesIO(main)
		hit = mr.raw_search(stream, [("", 192, [(0, len(main))])], probes)
		self.assertTrue(hit)
		path, offset, sample_offset = hit
		self.assertEqual("", path)
		self.assertEqual(min(main.find(p) for _, p in probes
		                     if main.find(p) != -1), offset)

	def test_audio_ahead_of_video(self):
		# the audio of the sample starts well before its video in the
		# main file: demuxing must start before the audio
		saved = (mr.PROBE_MIN_ES, mr.RAW_BACK_FACTOR, mr.RAW_BACK_EXTRA)
		mr.PROBE_MIN_ES, mr.RAW_BACK_FACTOR, mr.RAW_BACK_EXTRA = 0, 1, 192 * 8
		try:
			self._create_and_rebuild(make_main_and_sample(
				random.Random(12), audio_lead=15))
		finally:
			(mr.PROBE_MIN_ES, mr.RAW_BACK_FACTOR,
			 mr.RAW_BACK_EXTRA) = saved

	def test_false_raw_hit(self):
		# a probe found after the sample data: demuxing from there does
		# not find it, the whole main file is searched
		main_and_sample = make_main_and_sample(random.Random(11))
		main = main_and_sample[0]
		sample_probes = mr.sample_probes
		back = mr.RAW_BACK_FACTOR, mr.RAW_BACK_EXTRA
		pos = len(main) - 200
		while main.find(main[pos:pos + 32]) != pos:
			pos -= 1
		self.assertTrue(pos > len(main) // 2)
		mr.sample_probes = lambda *args: [(0, main[pos:pos + 32])]
		mr.RAW_BACK_FACTOR, mr.RAW_BACK_EXTRA = 0, 0
		try:
			self._create_and_rebuild(main_and_sample)
		finally:
			mr.sample_probes = sample_probes
			mr.RAW_BACK_FACTOR, mr.RAW_BACK_EXTRA = back

	def test_pid_not_in_main(self):
		# the sample data would have to be stored: refused
		main, sample = make_main_and_sample(random.Random(13))
		video_only = b"".join(
			main[o:o + 192] for o in range(0, len(main), 192)
			if ((bytearray(main[o + 5:o + 6])[0] & 0x1F) << 8 |
			    bytearray(main[o + 6:o + 7])[0]) != 0x1100)
		files = []
		try:
			for data in (video_only, sample):
				fd, path = tempfile.mkstemp(suffix=".m2ts")
				with os.fdopen(fd, "wb") as f:
					f.write(data)
				files.append(path)
			self.assertRaises(mr.RemuxError, mr.RemuxData.create,
			                  files[1], files[0])
		finally:
			for path in files:
				os.unlink(path)

	def test_damaged_sample(self):
		# a run of zero bytes, ending in the tail of a packet
		main, sample = make_main_and_sample(random.Random(6))
		sample = bytearray(sample)
		start = 192 * 10
		sample[start:start + 192 * 5 - 60] = b"\x00" * (192 * 5 - 60)
		# the tail of the damaged packet is taken as data of the PID of the
		# previous packet: here it is not, so it is patched
		self._create_and_rebuild((main, bytes(sample)), max_changed=256)

	def _create_and_rebuild(self, main_and_sample, remux=None,
	                        max_changed=64):
		"""Returns the created RemuxData. remux: use this one instead of
		creating it."""
		main, sample = main_and_sample
		files = []
		try:
			for data in (main, sample):
				fd, path = tempfile.mkstemp(suffix=".m2ts")
				with os.fdopen(fd, "wb") as f:
					f.write(data)
				files.append(path)
			main_path, sample_path = files

			if remux is None:
				remux = mr.RemuxData.create(sample_path, main_path)
			self.assertEqual(len(sample) // 192, remux.packet_count)
			changed = sum(p.changed_size for p in remux.pids.values())
			self.assertTrue(changed < max_changed, changed)

			block = remux.serialize()
			self.assertNoSampleData(block, sample, remux)
			self.assertEqual(b"M2TP", block[:4])
			self.assertEqual(len(block), struct.unpack("<I", block[4:8])[0])
			parsed = mr.RemuxData.parse(block[8:])
			self.assertEqual(remux.hint, parsed.hint)

			parsed.extract(main_path)
			fd, out_path = tempfile.mkstemp(suffix=".m2ts")
			os.close(fd)
			files.append(out_path)
			crc = parsed.rebuild(out_path)
			with open(out_path, "rb") as f:
				self.assertEqual(sample, f.read())
			self.assertEqual(crc32(sample) & 0xFFFFFFFF, crc)
			return remux
		finally:
			for path in files:
				os.unlink(path)

	def assertNoSampleData(self, block, sample, remux):
		"""Except for the signatures, the block has no ES data of the
		sample."""
		payload = bz2.decompress(block[20:])
		for p in remux.pids.values():
			payload = payload.replace(p.signature, b"")
		with tempfile.TemporaryFile() as f:
			f.write(sample)
			_, sample_es = mr.parse_sample(f, 192)
		for es in sample_es.values():
			for o in range(0, len(es) - 24, 499):
				piece = bytes(es[o:o + 24])
				if len(set(bytearray(piece))) > 4:
					self.assertFalse(piece in payload, o)

	def test_unknown_version(self):
		body = struct.pack("<BBHII", mr.VERSION + 1, 0, 192, 0, 0)
		self.assertRaises(mr.RemuxError, mr.RemuxData.parse, body)

if __name__ == "__main__":
	unittest.main()
