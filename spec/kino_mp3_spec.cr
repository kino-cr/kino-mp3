require "spec"
require "json"
require "../src/kino-mp3"

# Computes peak normalized cross-correlation (allowing codec group delay) between
# two signals to verify waveform accuracy independent of MP3 filterbank latency.
private def max_correlation(a : Slice(Float32), b : Slice(Float32), stride : Int32, offset : Int32, max_lag : Int32 = 2500) : Float64
  n = Math.min(a.size // stride, b.size // stride) - max_lag - 100
  return 0.0 if n <= 200
  start = 1500
  win = Math.min(4000, n - start)
  best = 0.0
  (0..max_lag).each do |lag|
    dot = 0.0
    ea = 0.0
    eb = 0.0
    win.times do |i|
      va = a[(start + i) * stride + offset].to_f64
      vb = b[(start + i + lag) * stride + offset].to_f64
      dot += va * vb
      ea += va * va
      eb += vb * vb
    end
    if ea > 1e-6 && eb > 1e-6
      c = dot / Math.sqrt(ea * eb)
      best = c if c > best
    end
  end
  best
end

describe Kino::MP3 do
  it "encodes and decodes stereo 48 kHz MP3 over IO streams with >0.98 waveform correlation" do
    frames = 12_000
    samples = Slice(Float32).new(frames * 2) do |i|
      f = i // 2
      ch = i % 2
      freq = ch == 0 ? 440.0 : 660.0
      (Math.sin(2.0 * Math::PI * freq * f / 48_000.0) * 0.55).to_f32
    end

    io = IO::Memory.new
    Kino::MP3.encode(io, samples, sample_rate: 48_000, channels: 2, bitrate: 192_000)
    io.rewind
    dec = Kino::MP3.decode(io)
    dec.sample_rate.should eq(48_000)
    dec.channels.should eq(2)
    dec.frames.should be >= frames

    corr_l = max_correlation(samples, dec.samples, 2, 0)
    corr_r = max_correlation(samples, dec.samples, 2, 1)
    corr_l.should be > 0.98
    corr_r.should be > 0.98
  end

  it "produces valid MP3s decoded by ffmpeg AND decodes real libmp3lame MP3s accurately" do
    ffmpeg = Process.find_executable("ffmpeg")
    ffprobe = Process.find_executable("ffprobe")
    next unless ffmpeg && ffprobe

    frames = 16_000
    samples = Slice(Float32).new(frames * 2) do |i|
      f = i // 2
      ch = i % 2
      freq = ch == 0 ? 330.0 : 495.0
      (Math.sin(2.0 * Math::PI * freq * f / 44_100.0) * 0.5).to_f32
    end

    kino_mp3 = File.tempfile("kino-mp3-enc", ".mp3")
    lame_mp3 = File.tempfile("lame-mp3-enc", ".mp3")
    ref_pcm = File.tempfile("kino-mp3-ref", ".f32")
    begin
      File.open(kino_mp3.path, "wb") do |io|
        Kino::MP3.encode(io, samples, sample_rate: 44_100, channels: 2, bitrate: 192_000)
      end

      # 1. ffprobe validates our MP3
      probe_out = IO::Memory.new
      Process.run(ffprobe, ["-v", "error", "-show_streams", "-of", "json", kino_mp3.path],
        output: probe_out, error: Process::Redirect::Close).success?.should be_true
      s = JSON.parse(probe_out.to_s)["streams"][0]
      s["codec_name"].as_s.should eq("mp3")
      s["sample_rate"].as_s.should eq("44100")
      s["channels"].as_i.should eq(2)

      # 2. ffmpeg decodes our MP3 to raw f32le PCM and matches original waveform!
      err = IO::Memory.new
      Process.run(ffmpeg, ["-y", "-v", "error", "-i", kino_mp3.path, "-f", "f32le", "-ac", "2", "-ar", "44100", ref_pcm.path],
        output: Process::Redirect::Close, error: err).success?.should be_true
      err.to_s.strip.should eq("")
      raw_bytes = File.read(ref_pcm.path).to_slice
      ff_samples = Slice(Float32).new(raw_bytes.size // 4) do |k|
        IO::ByteFormat::LittleEndian.decode(Float32, raw_bytes[k * 4, 4])
      end
      max_correlation(samples, ff_samples, 2, 0).should be > 0.98
      max_correlation(samples, ff_samples, 2, 1).should be > 0.98

      # 3. Encode with real libmp3lame (with ID3v2 header, MS stereo, bit reservoir) and decode with Kino::MP3!
      Process.run(ffmpeg, ["-y", "-v", "error", "-f", "f32le", "-ar", "44100", "-ac", "2", "-i", ref_pcm.path,
                           "-metadata", "title=KinoTest", "-c:a", "libmp3lame", "-b:a", "192k", lame_mp3.path],
        output: Process::Redirect::Close, error: err).success?.should be_true
      lame_dec = File.open(lame_mp3.path, "rb") { |io| Kino::MP3.decode(io) }
      lame_dec.sample_rate.should eq(44_100)
      lame_dec.channels.should eq(2)
      max_correlation(samples, lame_dec.samples, 2, 0).should be > 0.98
      max_correlation(samples, lame_dec.samples, 2, 1).should be > 0.98
    ensure
      kino_mp3.delete
      lame_mp3.delete
      ref_pcm.delete
    end
  end

  it "decodes MPEG-1 and MPEG-2 Layer II (MP2) streams across all allocation tables accurately" do
    ffmpeg = Process.find_executable("ffmpeg")
    next unless ffmpeg

    cases = [
      {48_000, 2, "384k"}, # Table B.2a
      {44_100, 2, "192k"}, # Table B.2b
      {48_000, 1, "32k"},  # Table B.2c
      {32_000, 2, "64k"},  # Table B.2d
      {24_000, 2, "64k"},  # MPEG-2 Table B.1
      {24_000, 1, "160k"}, # MPEG-2 Table B.1 (max alloc index 15)
    ]

    cases.each do |sr, ch, br|
      mp2_file = File.tempfile("kino-mp2", ".mp2")
      ref_pcm = File.tempfile("kino-mp2-ref", ".f32")
      begin
        expr = if ch == 2
                 "sine=f=440:r=#{sr}:d=1.5[a];sine=f=880:r=#{sr}:d=1.5[b];[a][b]amerge=inputs=2"
               else
                 "sine=f=440:r=#{sr}:d=1.5"
               end
        err = IO::Memory.new
        Process.run(ffmpeg, ["-y", "-v", "error", "-f", "lavfi", "-i", expr,
                             "-c:a", "mp2", "-b:a", br, mp2_file.path],
          output: Process::Redirect::Close, error: err).success?.should be_true
        Process.run(ffmpeg, ["-y", "-v", "error", "-i", mp2_file.path,
                             "-f", "f32le", "-ac", ch.to_s, "-ar", sr.to_s, ref_pcm.path],
          output: Process::Redirect::Close, error: err).success?.should be_true

        raw = File.read(ref_pcm.path).to_slice
        ff_samples = Slice(Float32).new(raw.size // 4) do |k|
          IO::ByteFormat::LittleEndian.decode(Float32, raw[k * 4, 4])
        end

        dec = File.open(mp2_file.path, "rb") { |io| Kino::MP3.decode(io) }
        dec.sample_rate.should eq(sr)
        dec.channels.should eq(ch)
        dec.frames.should eq(ff_samples.size // ch)

        max_correlation(ff_samples, dec.samples, ch, 0, 100).should be > 0.99
        max_correlation(ff_samples, dec.samples, ch, 1, 100).should be > 0.99 if ch == 2

        # Verify 440 Hz tone purity on channel 0 (> 0.95)
        n = Math.min(sr // 2, dec.frames - sr // 4)
        off = sr // 4
        re = im = energy = 0.0
        n.times do |i|
          v = dec.samples[(off + i) * ch].to_f64
          a = 2.0 * Math::PI * 440.0 * i / sr
          re += v * Math.cos(a)
          im += v * Math.sin(a)
          energy += v * v
        end
        purity = energy > 0.0 ? 2.0 * (re * re + im * im) / (n * energy) : 0.0
        purity.should be > 0.95
      ensure
        mp2_file.delete
        ref_pcm.delete
      end
    end
  end

  it "decodes MPEG-1 Layer II joint stereo (intensity stereo) and supports seeking" do
    # Build a synthetic MPEG-1 Layer II 48kHz 192kbps joint-stereo (mode=1, mode_ext=0 -> bound=4)
    # frame with a single active intensity-stereo subband (sb=4) and distinct L/R scalefactors.
    frame_bytes = (144 * 192_000) // 48_000 # 576 bytes
    bw = Kino::MP3::BitWriter.new(frame_bytes)
    # Header: sync=0x7FF, MPEG-1 (3), Layer II (2), no CRC (1), br_idx=10 (192k), sr_idx=1 (48k),
    # pad=0, priv=0, mode=1 (joint stereo), mode_ext=0 (bound=4), copy=0, orig=1, emph=0
    bw.write_bits(0x7FF_u32, 11)
    bw.write_bits(3_u32, 2)
    bw.write_bits(2_u32, 2)
    bw.write_bits(1_u32, 1)
    bw.write_bits(10_u32, 4)
    bw.write_bits(1_u32, 2)
    bw.write_bits(0_u32, 1)
    bw.write_bits(0_u32, 1)
    bw.write_bits(1_u32, 2)
    bw.write_bits(0_u32, 2)
    bw.write_bits(0_u32, 1)
    bw.write_bits(1_u32, 1)
    bw.write_bits(0_u32, 2)

    # Table B.2a (48kHz, 96 kbps/ch >= 56): sblimit=27, bound=4
    # Bit allocations: sb 0..3 (both channels, nbal=4) = 0; sb 4 (shared, nbal=4) = 5 (steps=15, 4b); sb 5..26 = 0
    4.times { bw.write_bits(0_u32, 8) } # sb 0..3, 2 channels x 4 bits
    bw.write_bits(5_u32, 4)             # sb 4 shared alloc = 5 -> steps=15 (4 bits/sample)
    (5...11).each { bw.write_bits(0_u32, 4) }
    (11...23).each { bw.write_bits(0_u32, 3) }
    (23...27).each { bw.write_bits(0_u32, 2) }

    # scfsi for sb 4: ch0 = 2 (1 scalefactor), ch1 = 2 (1 scalefactor)
    bw.write_bits(2_u32, 2)
    bw.write_bits(2_u32, 2)

    # Scalefactors for sb 4: ch0 = 6 (0.5), ch1 = 12 (0.125) -> 4:1 amplitude ratio
    bw.write_bits(6_u32, 6)
    bw.write_bits(12_u32, 6)

    # 12 granules x 3 samples for sb 4 (shared): alternate max positive (14) and max negative (0)
    12.times do |gr|
      3.times do |j|
        code = ((gr * 3 + j).even? ? 14_u32 : 0_u32)
        bw.write_bits(code, 4)
      end
    end
    bw.pad_to_bytes(frame_bytes)
    single_frame = bw.to_slice[0, frame_bytes]

    # Repeat 6 frames so PQMF filterbank reaches steady state and seek works
    stream = IO::Memory.new
    6.times { stream.write(single_frame) }
    stream.rewind

    dec = Kino::MP3::Decoder.new(stream)
    dec.sample_rate.should eq(48_000)
    dec.channels.should eq(2)
    buf = Slice(Float32).new(1152 * 6 * 2)
    got = dec.read(buf)
    got.should eq(1152 * 6)

    # Measure RMS in steady state (frames 2000..5000): L should be ~4x R
    el = er = 0.0
    (2000...5000).each do |f|
      el += buf[f * 2].to_f64 ** 2
      er += buf[f * 2 + 1].to_f64 ** 2
    end
    rms_l = Math.sqrt(el / 3000.0)
    rms_r = Math.sqrt(er / 3000.0)
    rms_l.should be > 0.05
    (rms_l / rms_r).should be_close(4.0, 0.05)

    # Seek back to frame 2304 and verify readable
    dec.seek(2304_i64)
    dec.current_frame.should eq(2304_i64)
    seek_buf = Slice(Float32).new(1152 * 2)
    dec.read(seek_buf).should eq(1152)
  end

  it "auto-finishes streams with Encoder.open, returns block value, and tolerates manual finish" do
    frames = 4_000
    samples = Slice(Float32).new(frames * 2) do |i|
      (Math.sin(2.0 * Math::PI * 440.0 * (i // 2) / 48_000.0) * 0.5).to_f32
    end

    io = IO::Memory.new
    ret = Kino::MP3::Encoder.open(io, sample_rate: 48_000, channels: 2, bitrate: 192_000) do |enc|
      enc.write_interleaved(samples)
      :mp3_done
    end
    ret.should eq(:mp3_done)
    io.rewind
    dec = Kino::MP3.decode(io)
    dec.sample_rate.should eq(48_000)
    dec.channels.should eq(2)
    dec.frames.should be >= frames

    io2 = IO::Memory.new
    Kino::MP3::Encoder.open(io2, sample_rate: 48_000, channels: 2, bitrate: 192_000) do |enc|
      enc.write_interleaved(samples)
      enc.finish
      123
    end.should eq(123)
    io2.rewind
    dec2 = Kino::MP3.decode(io2)
    dec2.frames.should eq(dec.frames)
  end

  it "encodes MPEG-1 Layer III across 32..320 kbit/s (32, 44.1, 48 kHz) verified by Kino::MP3::Decoder and ffmpeg" do
    ffmpeg = Process.find_executable("ffmpeg")

    # Test full bitrate range (32..320 kbps) across all 3 MPEG-1 sample rates, mono & stereo
    cases = [
      {48_000, 1, 32_000, 0.95},
      {48_000, 2, 32_000, 0.90},
      {44_100, 1, 40_000, 0.96},
      {44_100, 2, 48_000, 0.95},
      {32_000, 2, 56_000, 0.97},
      {44_100, 2, 128_000, 0.98},
      {32_000, 1, 320_000, 0.99}, # exercises 12-bit part2_3_length <= 4095 clamp
      {48_000, 2, 320_000, 0.99},
    ]

    cases.each do |sr, ch, br, min_corr|
      frames = 11_520
      samples = Slice(Float32).new(frames * ch) do |i|
        f = i // ch
        c = i % ch
        freq = c == 0 ? 440.0 : 660.0
        (Math.sin(2.0 * Math::PI * freq * f / sr.to_f64) * 0.5).to_f32
      end

      mp3_bytes = Kino::MP3.encode(samples, sample_rate: sr, channels: ch, bitrate: br)

      dec = Kino::MP3.decode(mp3_bytes)
      dec.sample_rate.should eq(sr)
      dec.channels.should eq(ch)
      dec.frames.should be >= frames
      ch.times do |c|
        max_correlation(samples, dec.samples, ch, c).should be > min_corr
      end

      if ffmpeg
        stdout = IO::Memory.new
        err = IO::Memory.new
        st = Process.run(
          ffmpeg,
          ["-v", "warning", "-f", "mp3", "-i", "pipe:0", "-f", "f32le", "-"],
          input: IO::Memory.new(mp3_bytes),
          output: stdout,
          error: err
        )
        err.to_s.strip.should eq("")
        st.success?.should be_true
        raw = stdout.to_slice
        ff_samples = Slice(Float32).new(raw.size // 4) do |k|
          IO::ByteFormat::LittleEndian.decode(Float32, raw[k * 4, 4])
        end
        ch.times do |c|
          max_correlation(samples, ff_samples, ch, c).should be > min_corr
        end
      end
    end
  end

  it "encodes MPEG-2 Layer III across 16, 22.05, 24 kHz and 8..160 kbit/s verified by Kino::MP3::Decoder and ffmpeg" do
    ffmpeg = Process.find_executable("ffmpeg")

    # Verify all valid MPEG-2 bitrates (8..160 kbps) produce valid zero-warning bitstreams,
    # and check high waveform correlation across sample rates & bitrates.
    cases = [
      {16_000, 1, 8_000, 0.85},
      {24_000, 1, 16_000, 0.94},
      {22_050, 2, 24_000, 0.92},
      {16_000, 2, 32_000, 0.96},
      {22_050, 1, 64_000, 0.98},
      {24_000, 2, 64_000, 0.98},
      {22_050, 2, 128_000, 0.99},
      {16_000, 1, 160_000, 0.99}, # exercises 12-bit part2_3_length <= 4095 clamp
      {24_000, 2, 160_000, 0.99},
    ]

    cases.each do |sr, ch, br, min_corr|
      frames = 9_216
      samples = Slice(Float32).new(frames * ch) do |i|
        f = i // ch
        c = i % ch
        freq = c == 0 ? 440.0 : 660.0
        (Math.sin(2.0 * Math::PI * freq * f / sr.to_f64) * 0.5).to_f32
      end

      mp3_bytes = Kino::MP3.encode(samples, sample_rate: sr, channels: ch, bitrate: br)

      dec = Kino::MP3.decode(mp3_bytes)
      dec.sample_rate.should eq(sr)
      dec.channels.should eq(ch)
      dec.frames.should be >= frames
      ch.times do |c|
        max_correlation(samples, dec.samples, ch, c).should be > min_corr
      end

      if ffmpeg
        stdout = IO::Memory.new
        err = IO::Memory.new
        st = Process.run(
          ffmpeg,
          ["-v", "warning", "-f", "mp3", "-i", "pipe:0", "-f", "f32le", "-"],
          input: IO::Memory.new(mp3_bytes),
          output: stdout,
          error: err
        )
        err.to_s.strip.should eq("")
        st.success?.should be_true
        raw = stdout.to_slice
        ff_samples = Slice(Float32).new(raw.size // 4) do |k|
          IO::ByteFormat::LittleEndian.decode(Float32, raw[k * 4, 4])
        end
        ch.times do |c|
          max_correlation(samples, ff_samples, ch, c).should be > min_corr
        end
      end
    end

    # Also verify extreme low-bitrate edge case (8 kbps stereo @ 24 kHz) produces a clean zero-warning MP3 stream
    if ffmpeg
      tiny = Slice(Float32).new(2304 * 2, 0.0_f32)
      mp3_8k = Kino::MP3.encode(tiny, sample_rate: 24_000, channels: 2, bitrate: 8_000)
      dec_8k = Kino::MP3.decode(mp3_8k)
      dec_8k.sample_rate.should eq(24_000)
      dec_8k.channels.should eq(2)
      err = IO::Memory.new
      st = Process.run(
        ffmpeg,
        ["-v", "warning", "-f", "mp3", "-i", "pipe:0", "-f", "null", "-"],
        input: IO::Memory.new(mp3_8k),
        output: Process::Redirect::Close,
        error: err
      )
      err.to_s.strip.should eq("")
      st.success?.should be_true
    end

    # Reject invalid bitrates and sample rates
    expect_raises(ArgumentError) { Kino::MP3::Encoder.new(IO::Memory.new, sample_rate: 48_000, bitrate: 24_000) }
    expect_raises(ArgumentError) { Kino::MP3::Encoder.new(IO::Memory.new, sample_rate: 24_000, bitrate: 192_000) }
    expect_raises(ArgumentError) { Kino::MP3::Encoder.new(IO::Memory.new, sample_rate: 96_000, bitrate: 128_000) }
  end
end
