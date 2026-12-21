#!/usr/bin/env python
# -*- coding: utf-8 -*-

import os
import random
import struct
import tempfile
import unittest

from resample.bluray import NalConverter, AVC_DROPPED_NALS
from resample.bluray import extract_tracks, find_transport_streams
from resample.main import TrackData

def random_nal_body(rnd, size):
	"""NAL payload without zero bytes: never contains a start code."""
	return bytes(bytearray(rnd.randint(1, 255) for _ in range(size)))

def annexb(nals):
	return b"".join(b"\x00\x00\x00\x01" + n for n in nals)

def avcc(nals):
	return b"".join(struct.pack(">I", len(n)) + n for n in nals
	                if n[0] & 0x1F not in AVC_DROPPED_NALS)

def ts_packets(pid, pes_payload, stream_id=0xE0):
	"""M2TS packets (192 bytes) carrying one PES packet."""
	pes = b"\x00\x00\x01" + bytes(bytearray([stream_id])) + \
	      b"\x00\x00\x80\x80\x05" + b"\x21\x00\x01\x00\x01" + pes_payload
	packets = []
	first = True
	while pes:
		piece = pes[:184]
		pes = pes[184:]
		b1 = (0x40 if first else 0) | (pid >> 8)
		if len(piece) < 184:
			stuffing = 184 - len(piece) - 1
			adaptation = bytes(bytearray([stuffing]))
			if stuffing:
				adaptation += b"\x00" + b"\xff" * (stuffing - 1)
			header = bytes(bytearray([0x47, b1, pid & 0xFF, 0x30]))
			packet = header + adaptation + piece
		else:
			header = bytes(bytearray([0x47, b1, pid & 0xFF, 0x10]))
			packet = header + piece
		assert len(packet) == 188
		packets.append(b"\x00\x00\x00\x00" + packet)
		first = False
	return packets

class TestNalConverter(unittest.TestCase):
	def test_conversion(self):
		rnd = random.Random(1)
		nals = [b"\x09\x10",  # access unit delimiter: dropped
		        b"\x67" + random_nal_body(rnd, 30),
		        b"\x68" + random_nal_body(rnd, 5),
		        b"\x65" + random_nal_body(rnd, 1000),
		        b"\x09\x10",
		        b"\x41" + random_nal_body(rnd, 500)]
		stream = annexb(nals) + b"\x00\x00\x00\x01\x09\x10"
		conv = NalConverter(AVC_DROPPED_NALS)
		out = bytearray()
		# feed in small pieces to test NAL units spanning feeds
		for i in range(0, len(stream), 7):
			out += conv.feed(stream[i:i + 7])
		self.assertEqual(avcc(nals), bytes(out))

	def test_trailing_zeros_stripped(self):
		conv = NalConverter(AVC_DROPPED_NALS)
		out = conv.feed(b"\x00\x00\x01\x41\xAA\x00\x00\x00\x00\x01\x41")
		self.assertEqual(b"\x00\x00\x00\x02\x41\xAA", bytes(out))

class TestExtractTracks(unittest.TestCase):
	def test_m2ts(self):
		rnd = random.Random(2)
		packets = []
		video_aus = []
		audio_frames = []
		for i in range(40):
			au = [b"\x09\x10", b"\x67" + random_nal_body(rnd, 20),
			      b"\x68" + random_nal_body(rnd, 4),
			      b"\x65" + random_nal_body(rnd, rnd.randint(300, 3000))]
			video_aus.append(au)
			packets += ts_packets(0x1011, annexb(au))
			frame = b"\x7f\xfe\x80\x01" + random_nal_body(rnd, 400)
			audio_frames.append(frame)
			packets += ts_packets(0x1100, frame, 0xBD)

		# the sample starts at the 10th access unit / audio frame
		video = b"".join(avcc(au) for au in video_aus[10:30])
		audio = b"".join(audio_frames[10:30])

		tracks = {}
		for number, codec, data in ((1, "V_MPEG4/ISO/AVC", video),
		                            (2, "A_DTS", audio)):
			track = TrackData()
			track.track_number = number
			track.codec = codec
			track.data_length = len(data)
			track.signature_bytes = data[:256]
			track.track_file = None
			tracks[number] = track

		fd, path = tempfile.mkstemp(suffix=".m2ts")
		try:
			with os.fdopen(fd, "wb") as m2ts:
				m2ts.write(b"".join(packets))
			with open(path, "rb") as stream:
				self.assertEqual(1, len(find_transport_streams(stream)))
			extract_tracks(tracks, path)
		finally:
			os.unlink(path)

		for number, data in ((1, video), (2, audio)):
			track = tracks[number]
			self.assertTrue(track.match_offset > 0)
			track.track_file.seek(0)
			self.assertEqual(data, track.track_file.read())
			track.track_file.close()

if __name__ == "__main__":
	unittest.main()
