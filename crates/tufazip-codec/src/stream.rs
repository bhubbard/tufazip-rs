//! Streaming token I/O and `TZC1` chunked container format.
//!
//! Lifts the legacy `u32` token count limit to `u64` and provides bounded-RAM
//! streaming `.pp` token readers/writers alongside parallel multi-chunk
//! compression and decompression orchestration.

#![allow(dead_code)]

use std::fs::{self, File};
use std::io::{BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::Path;

use crate::error::CodecError;

/// Four-byte magic prefix identifying a `TZC1` chunked compressed stream.
pub const CHUNKED_MAGIC: [u8; 4] = *b"TZC1";

/// Current wire format version for `TZC1` chunked streams.
pub const CHUNKED_FORMAT_VERSION: u16 = 1;

/// Fixed serialized size in bytes of [`ChunkedHeader`] on the wire.
pub const CHUNKED_HEADER_BYTES: usize = 36;

/// Fixed serialized size in bytes of [`ChunkFrameHeader`] on the wire.
pub const CHUNK_FRAME_HEADER_BYTES: usize = 16;

/// Detected container format at the start of a compressed `tufazip` stream.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StreamFormat {
    /// Legacy unchunked stream prefixed by a 4-byte big-endian `u32` token count.
    LegacyU32 {
        /// Total number of `u16` tokens recorded in the legacy header.
        original_len: u32,
    },
    /// Chunked `TZC1` v1 stream supporting `u64` token counts and framed chunks.
    ChunkedV1(ChunkedHeader),
}

/// Fixed 36-byte big-endian header for a `TZC1` chunked compressed stream.
///
/// Wire layout:
/// `magic(4) + version(2) + flags(2) + total_tokens(8) + chunk_size_tokens(8) + online_update_len(4) + num_chunks(8)`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChunkedHeader {
    /// Container format version (must equal [`CHUNKED_FORMAT_VERSION`]).
    pub version: u16,
    /// Reserved bitflags (currently `0`).
    pub flags: u16,
    /// Total number of `u16` tokens across all chunks.
    pub total_tokens: u64,
    /// Nominal maximum number of tokens per chunk.
    pub chunk_size_tokens: u64,
    /// Online model update interval in tokens.
    pub online_update_len: u32,
    /// Total number of chunk frames following this header.
    pub num_chunks: u64,
}

impl ChunkedHeader {
    /// Serializes this header as 36 big-endian bytes (including `TZC1` magic).
    ///
    /// # Errors
    ///
    /// Returns [`CodecError::Io`] if writing to `writer` fails.
    pub fn write_to<W: Write>(&self, writer: &mut W) -> Result<(), CodecError> {
        let mut buf = [0u8; CHUNKED_HEADER_BYTES];
        buf[0..4].copy_from_slice(&CHUNKED_MAGIC);
        buf[4..6].copy_from_slice(&self.version.to_be_bytes());
        buf[6..8].copy_from_slice(&self.flags.to_be_bytes());
        buf[8..16].copy_from_slice(&self.total_tokens.to_be_bytes());
        buf[16..24].copy_from_slice(&self.chunk_size_tokens.to_be_bytes());
        buf[24..28].copy_from_slice(&self.online_update_len.to_be_bytes());
        buf[28..36].copy_from_slice(&self.num_chunks.to_be_bytes());
        writer.write_all(&buf)?;
        Ok(())
    }

    /// Reads and validates a full 36-byte [`ChunkedHeader`] including the `TZC1` magic.
    ///
    /// # Errors
    ///
    /// Returns [`CodecError::Io`] on read failure, or [`CodecError::InvalidData`] if
    /// the magic prefix or format version is invalid.
    pub fn read_from<R: Read>(reader: &mut R) -> Result<Self, CodecError> {
        let mut magic = [0u8; 4];
        reader.read_exact(&mut magic)?;
        if magic != CHUNKED_MAGIC {
            return Err(CodecError::InvalidData(format!(
                "invalid chunked stream magic: expected {CHUNKED_MAGIC:?}, got {magic:?}"
            )));
        }
        Self::read_from_after_magic(reader)
    }

    /// Reads and validates the 32 bytes following [`CHUNKED_MAGIC`].
    ///
    /// # Errors
    ///
    /// Returns [`CodecError::Io`] on read failure, or [`CodecError::InvalidData`] if
    /// `version` does not match [`CHUNKED_FORMAT_VERSION`].
    pub fn read_from_after_magic<R: Read>(reader: &mut R) -> Result<Self, CodecError> {
        let mut buf = [0u8; CHUNKED_HEADER_BYTES - 4];
        reader.read_exact(&mut buf)?;

        let version = u16::from_be_bytes([buf[0], buf[1]]);
        if version != CHUNKED_FORMAT_VERSION {
            return Err(CodecError::InvalidData(format!(
                "unsupported TZC1 version {version}; expected {CHUNKED_FORMAT_VERSION}"
            )));
        }

        let flags = u16::from_be_bytes([buf[2], buf[3]]);
        let total_tokens = u64::from_be_bytes([
            buf[4], buf[5], buf[6], buf[7], buf[8], buf[9], buf[10], buf[11],
        ]);
        let chunk_size_tokens = u64::from_be_bytes([
            buf[12], buf[13], buf[14], buf[15], buf[16], buf[17], buf[18], buf[19],
        ]);
        let online_update_len = u32::from_be_bytes([buf[20], buf[21], buf[22], buf[23]]);
        let num_chunks = u64::from_be_bytes([
            buf[24], buf[25], buf[26], buf[27], buf[28], buf[29], buf[30], buf[31],
        ]);

        Ok(Self {
            version,
            flags,
            total_tokens,
            chunk_size_tokens,
            online_update_len,
            num_chunks,
        })
    }
}

/// Fixed 16-byte big-endian frame header preceding each compressed chunk payload.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChunkFrameHeader {
    /// Number of decoded `u16` tokens contained in this chunk.
    pub chunk_tokens: u64,
    /// Byte length of the compressed payload immediately following this header.
    pub payload_bytes: u64,
}

impl ChunkFrameHeader {
    /// Serializes this frame header as 16 big-endian bytes.
    ///
    /// # Errors
    ///
    /// Returns [`CodecError::Io`] if writing to `writer` fails.
    pub fn write_to<W: Write>(&self, writer: &mut W) -> Result<(), CodecError> {
        let mut buf = [0u8; CHUNK_FRAME_HEADER_BYTES];
        buf[0..8].copy_from_slice(&self.chunk_tokens.to_be_bytes());
        buf[8..16].copy_from_slice(&self.payload_bytes.to_be_bytes());
        writer.write_all(&buf)?;
        Ok(())
    }

    /// Reads a 16-byte big-endian [`ChunkFrameHeader`] from `reader`.
    ///
    /// # Errors
    ///
    /// Returns [`CodecError::Io`] if reading from `reader` fails.
    pub fn read_from<R: Read>(reader: &mut R) -> Result<Self, CodecError> {
        let mut buf = [0u8; CHUNK_FRAME_HEADER_BYTES];
        reader.read_exact(&mut buf)?;
        let chunk_tokens = u64::from_be_bytes([
            buf[0], buf[1], buf[2], buf[3], buf[4], buf[5], buf[6], buf[7],
        ]);
        let payload_bytes = u64::from_be_bytes([
            buf[8], buf[9], buf[10], buf[11], buf[12], buf[13], buf[14], buf[15],
        ]);
        Ok(Self {
            chunk_tokens,
            payload_bytes,
        })
    }
}

/// Inspects the start of a compressed stream to distinguish `TZC1` chunked format
/// from the legacy `u32` big-endian length prefix.
///
/// If the first 4 bytes equal [`CHUNKED_MAGIC`] (`b"TZC1"`), the full [`ChunkedHeader`]
/// is parsed and [`StreamFormat::ChunkedV1`] is returned. Otherwise, the reader seeks
/// back to [`SeekFrom::Start(0)`](SeekFrom::Start), reads the 4-byte big-endian `u32`
/// token count, and returns [`StreamFormat::LegacyU32`].
///
/// # Theoretical Legacy Collision
///
/// A legacy unchunked stream whose `u32` big-endian `original_len` happens to equal
/// `0x545A4331` (`1_415_201_585` tokens, ~2.83 GB `.pp`) starts with the exact bytes
/// `b"TZC1"` and will be classified as [`StreamFormat::ChunkedV1`] unless
/// disambiguated externally.
///
/// # Errors
///
/// Returns [`CodecError::Io`] on read/seek failure, or [`CodecError::InvalidData`] if
/// a `TZC1` header is malformed or has an unsupported version.
pub fn detect_stream_format<R: Read + Seek>(reader: &mut R) -> Result<StreamFormat, CodecError> {
    let mut magic = [0u8; 4];
    reader.read_exact(&mut magic)?;
    if magic == CHUNKED_MAGIC {
        let header = ChunkedHeader::read_from_after_magic(reader)?;
        Ok(StreamFormat::ChunkedV1(header))
    } else {
        reader.seek(SeekFrom::Start(0))?;
        let mut len_buf = [0u8; 4];
        reader.read_exact(&mut len_buf)?;
        Ok(StreamFormat::LegacyU32 {
            original_len: u32::from_be_bytes(len_buf),
        })
    }
}

/// Bounded-RAM streaming reader for big-endian `u16` `.pp` token streams.
#[derive(Debug)]
pub struct TokenReader<R> {
    reader: BufReader<R>,
    total_tokens: u64,
    remaining_tokens: u64,
}

impl<R: Read> TokenReader<R> {
    /// Creates a new [`TokenReader`] for a stream of `total_bytes` bytes.
    ///
    /// # Errors
    ///
    /// Returns [`CodecError::InvalidData`] if `total_bytes` is not divisible by 2.
    pub fn new(reader: R, total_bytes: u64) -> Result<Self, CodecError> {
        if total_bytes % 2 != 0 {
            return Err(CodecError::InvalidData(format!(
                "token stream byte length {total_bytes} is not even"
            )));
        }
        let total_tokens = total_bytes / 2;
        Ok(Self {
            reader: BufReader::new(reader),
            total_tokens,
            remaining_tokens: total_tokens,
        })
    }

    /// Returns the total number of `u16` tokens in the stream.
    #[must_use]
    pub fn total_tokens(&self) -> u64 {
        self.total_tokens
    }

    /// Returns the number of unread `u16` tokens remaining in the stream.
    #[must_use]
    pub fn remaining_tokens(&self) -> u64 {
        self.remaining_tokens
    }

    /// Reads up to `max_tokens` big-endian `u16` tokens into `buf`, clearing `buf` first.
    ///
    /// Returns the number of tokens read (`0` when the stream is exhausted).
    ///
    /// # Errors
    ///
    /// Returns [`CodecError::Io`] if the underlying reader fails or hits unexpected EOF.
    pub fn read_chunk(
        &mut self,
        max_tokens: usize,
        buf: &mut Vec<u16>,
    ) -> Result<usize, CodecError> {
        buf.clear();
        let to_read = (max_tokens as u64).min(self.remaining_tokens) as usize;
        if to_read == 0 {
            return Ok(0);
        }

        buf.reserve(to_read);
        let mut scratch = [0u8; 8192];
        let mut left = to_read;
        while left > 0 {
            let batch = left.min(scratch.len() / 2);
            let byte_slice = &mut scratch[..batch * 2];
            self.reader.read_exact(byte_slice)?;
            for pair in byte_slice.chunks_exact(2) {
                buf.push(u16::from_be_bytes([pair[0], pair[1]]));
            }
            left -= batch;
        }
        self.remaining_tokens -= to_read as u64;
        Ok(to_read)
    }
}

/// Bounded-RAM streaming writer for big-endian `u16` `.pp` token streams.
#[derive(Debug)]
pub struct TokenWriter<W: Write> {
    writer: BufWriter<W>,
}

impl<W: Write> TokenWriter<W> {
    /// Wraps `writer` in a buffered [`TokenWriter`].
    #[must_use]
    pub fn new(writer: W) -> Self {
        Self {
            writer: BufWriter::new(writer),
        }
    }

    /// Writes a slice of `u16` tokens in big-endian byte order.
    ///
    /// # Errors
    ///
    /// Returns [`CodecError::Io`] if writing to the underlying writer fails.
    pub fn write_chunk(&mut self, tokens: &[u16]) -> Result<(), CodecError> {
        let mut scratch = [0u8; 8192];
        for chunk in tokens.chunks(scratch.len() / 2) {
            let byte_len = chunk.len() * 2;
            for (dst, &tok) in scratch[..byte_len].chunks_exact_mut(2).zip(chunk) {
                dst.copy_from_slice(&tok.to_be_bytes());
            }
            self.writer.write_all(&scratch[..byte_len])?;
        }
        Ok(())
    }

    /// Flushes all buffered bytes to the underlying writer.
    ///
    /// # Errors
    ///
    /// Returns [`CodecError::Io`] if flushing fails.
    pub fn flush(&mut self) -> Result<(), CodecError> {
        self.writer.flush()?;
        Ok(())
    }

    /// Flushes buffered bytes and returns the underlying writer.
    ///
    /// # Errors
    ///
    /// Returns [`CodecError::Io`] if flushing the internal buffer fails.
    pub fn into_inner(self) -> Result<W, CodecError> {
        self.writer
            .into_inner()
            .map_err(|err| CodecError::Io(err.into_error()))
    }
}

/// Inspects a `.pp` token file's metadata to return its `u16` token count without reading it.
///
/// # Errors
///
/// Returns [`CodecError::Io`] if file metadata cannot be read, or
/// [`CodecError::InvalidData`] if the byte length is not even.
pub fn inspect_token_file_len(path: &Path) -> Result<u64, CodecError> {
    let len = fs::metadata(path)?.len();
    if len % 2 != 0 {
        return Err(CodecError::InvalidData(format!(
            "token file {} has odd byte length {len}",
            path.display()
        )));
    }
    Ok(len / 2)
}

/// Output produced by compressing a single chunk.
#[derive(Debug, Clone)]
pub struct ChunkCompressOutput {
    /// Number of input `u16` tokens encoded into `payload`.
    pub chunk_tokens: u64,
    /// Compressed byte payload for this chunk.
    pub payload: Vec<u8>,
    /// Total modeled cross-entropy bits reported for this chunk.
    pub modeled_bits: f64,
}

/// Compresses `input_path` into a `TZC1` chunked stream at `output_path`.
///
/// Reads bounded batches of up to `parallel_chunks` chunks via [`TokenReader`],
/// compresses sequentially when `parallel_chunks == 1` or in parallel via
/// [`std::thread::scope`] when `parallel_chunks > 1`, and writes the [`ChunkedHeader`]
/// followed by [`ChunkFrameHeader`] + `payload` in strict chunk order.
///
/// Returns `(total_compressed_bytes, total_modeled_bits)` where `total_compressed_bytes`
/// is the total number of bytes written to `output_path`.
///
/// # Errors
///
/// Returns [`CodecError::InvalidConfig`] if `chunk_size_tokens == 0` or
/// `parallel_chunks == 0`, [`CodecError::InvalidData`] if the input file length does
/// not match `total_tokens` or a chunk callback returns an inconsistent token count,
/// [`CodecError::Io`] on filesystem I/O failure, or any error returned by `compress_chunk`.
pub fn run_chunked_compress<F>(
    input_path: &Path,
    output_path: &Path,
    total_tokens: u64,
    chunk_size_tokens: u64,
    online_update_len: u32,
    parallel_chunks: usize,
    compress_chunk: F,
) -> Result<(u64, f64), CodecError>
where
    F: Fn(u64, Vec<u16>) -> Result<ChunkCompressOutput, CodecError> + Send + Sync,
{
    if chunk_size_tokens == 0 {
        return Err(CodecError::InvalidConfig(
            "chunk_size_tokens must be greater than 0".to_owned(),
        ));
    }
    if parallel_chunks == 0 {
        return Err(CodecError::InvalidConfig(
            "parallel_chunks must be greater than 0".to_owned(),
        ));
    }
    let chunk_size_usize = usize::try_from(chunk_size_tokens).map_err(|_| {
        CodecError::InvalidConfig(format!(
            "chunk_size_tokens {chunk_size_tokens} exceeds platform usize::MAX"
        ))
    })?;

    let in_file = File::open(input_path)?;
    let in_bytes = in_file.metadata()?.len();
    let mut token_reader = TokenReader::new(in_file, in_bytes)?;
    if token_reader.total_tokens() != total_tokens {
        return Err(CodecError::InvalidData(format!(
            "input token count {} does not match expected total_tokens {total_tokens}",
            token_reader.total_tokens()
        )));
    }

    let num_chunks = if total_tokens == 0 {
        0
    } else {
        total_tokens.div_ceil(chunk_size_tokens)
    };
    let header = ChunkedHeader {
        version: CHUNKED_FORMAT_VERSION,
        flags: 0,
        total_tokens,
        chunk_size_tokens,
        online_update_len,
        num_chunks,
    };

    let out_file = File::create(output_path)?;
    let mut writer = BufWriter::new(out_file);
    header.write_to(&mut writer)?;
    let mut total_compressed_bytes = CHUNKED_HEADER_BYTES as u64;
    let mut total_modeled_bits = 0.0_f64;

    let mut next_chunk_idx = 0_u64;
    while next_chunk_idx < num_chunks {
        let batch_count = (parallel_chunks as u64).min(num_chunks - next_chunk_idx) as usize;

        if parallel_chunks == 1 {
            let mut buf = Vec::new();
            let read_len = token_reader.read_chunk(chunk_size_usize, &mut buf)?;
            if read_len == 0 {
                return Err(CodecError::InvalidData(
                    "unexpected EOF while reading chunked input tokens".to_owned(),
                ));
            }
            let out = compress_chunk(next_chunk_idx, buf)?;
            write_chunk_output(
                &mut writer,
                read_len as u64,
                out,
                &mut total_compressed_bytes,
                &mut total_modeled_bits,
            )?;
            next_chunk_idx += 1;
        } else {
            let mut batch = Vec::with_capacity(batch_count);
            for offset in 0..batch_count {
                let mut buf = Vec::new();
                let read_len = token_reader.read_chunk(chunk_size_usize, &mut buf)?;
                if read_len == 0 {
                    return Err(CodecError::InvalidData(
                        "unexpected EOF while reading chunked input tokens".to_owned(),
                    ));
                }
                batch.push((next_chunk_idx + offset as u64, read_len as u64, buf));
            }

            let expected_lens: Vec<u64> = batch.iter().map(|(_, len, _)| *len).collect();
            let compress_ref = &compress_chunk;
            let outputs = std::thread::scope(|scope| {
                let handles: Vec<_> = batch
                    .into_iter()
                    .map(|(chunk_idx, _, tokens)| {
                        scope.spawn(move || compress_ref(chunk_idx, tokens))
                    })
                    .collect();

                let mut collected = Vec::with_capacity(handles.len());
                for handle in handles {
                    let res = handle.join().map_err(|_| {
                        CodecError::InvalidData(
                            "chunk compression worker thread panicked".to_owned(),
                        )
                    })??;
                    collected.push(res);
                }
                Ok::<Vec<ChunkCompressOutput>, CodecError>(collected)
            })?;

            for (expected_len, out) in expected_lens.into_iter().zip(outputs) {
                write_chunk_output(
                    &mut writer,
                    expected_len,
                    out,
                    &mut total_compressed_bytes,
                    &mut total_modeled_bits,
                )?;
            }
            next_chunk_idx += batch_count as u64;
        }
    }

    writer.flush()?;
    Ok((total_compressed_bytes, total_modeled_bits))
}

fn write_chunk_output<W: Write>(
    writer: &mut W,
    expected_tokens: u64,
    out: ChunkCompressOutput,
    total_compressed_bytes: &mut u64,
    total_modeled_bits: &mut f64,
) -> Result<(), CodecError> {
    if out.chunk_tokens != expected_tokens {
        return Err(CodecError::InvalidData(format!(
            "chunk compressor reported {} tokens, expected {expected_tokens}",
            out.chunk_tokens
        )));
    }
    let payload_bytes = out.payload.len() as u64;
    let frame = ChunkFrameHeader {
        chunk_tokens: out.chunk_tokens,
        payload_bytes,
    };
    frame.write_to(writer)?;
    writer.write_all(&out.payload)?;
    *total_compressed_bytes += CHUNK_FRAME_HEADER_BYTES as u64 + payload_bytes;
    *total_modeled_bits += out.modeled_bits;
    Ok(())
}

/// Decompresses a `TZC1` chunked stream from `input_path` into a `.pp` token file at `output_path`.
///
/// Reads bounded batches of up to `parallel_chunks` chunk frames from `input_path`,
/// decompresses sequentially when `parallel_chunks == 1` or in parallel via
/// [`std::thread::scope`] when `parallel_chunks > 1`, and writes decoded `u16` tokens
/// in strict chunk order via [`TokenWriter`], verifying that the total decoded token
/// count equals `header.total_tokens`.
///
/// Returns the total number of decoded `u16` tokens written to `output_path`.
///
/// # Errors
///
/// Returns [`CodecError::InvalidConfig`] if `parallel_chunks == 0`,
/// [`CodecError::InvalidData`] if the stream header mismatches `header`, a chunk
/// decodes to the wrong token count, or total decoded tokens != `header.total_tokens`,
/// [`CodecError::Io`] on filesystem I/O failure, or any error returned by `decompress_chunk`.
pub fn run_chunked_decompress<F>(
    input_path: &Path,
    output_path: &Path,
    header: &ChunkedHeader,
    parallel_chunks: usize,
    decompress_chunk: F,
) -> Result<u64, CodecError>
where
    F: Fn(u64, u64, Vec<u8>) -> Result<Vec<u16>, CodecError> + Send + Sync,
{
    if parallel_chunks == 0 {
        return Err(CodecError::InvalidConfig(
            "parallel_chunks must be greater than 0".to_owned(),
        ));
    }

    let in_file = File::open(input_path)?;
    let mut reader = BufReader::new(in_file);
    let file_header = ChunkedHeader::read_from(&mut reader)?;
    if &file_header != header {
        return Err(CodecError::InvalidData(
            "input TZC1 header does not match expected ChunkedHeader".to_owned(),
        ));
    }

    let out_file = File::create(output_path)?;
    let mut token_writer = TokenWriter::new(out_file);
    let mut total_decoded = 0_u64;

    let mut next_chunk_idx = 0_u64;
    while next_chunk_idx < header.num_chunks {
        let batch_count = (parallel_chunks as u64).min(header.num_chunks - next_chunk_idx) as usize;

        if parallel_chunks == 1 {
            let (frame, payload) = read_chunk_frame(&mut reader)?;
            let tokens = decompress_chunk(next_chunk_idx, frame.chunk_tokens, payload)?;
            write_decoded_chunk(
                &mut token_writer,
                frame.chunk_tokens,
                &tokens,
                &mut total_decoded,
            )?;
            next_chunk_idx += 1;
        } else {
            let mut batch = Vec::with_capacity(batch_count);
            for offset in 0..batch_count {
                let (frame, payload) = read_chunk_frame(&mut reader)?;
                batch.push((next_chunk_idx + offset as u64, frame, payload));
            }

            let expected_lens: Vec<u64> = batch.iter().map(|(_, f, _)| f.chunk_tokens).collect();
            let decompress_ref = &decompress_chunk;
            let decoded_batch = std::thread::scope(|scope| {
                let handles: Vec<_> = batch
                    .into_iter()
                    .map(|(chunk_idx, frame, payload)| {
                        scope.spawn(move || decompress_ref(chunk_idx, frame.chunk_tokens, payload))
                    })
                    .collect();

                let mut collected = Vec::with_capacity(handles.len());
                for handle in handles {
                    let res = handle.join().map_err(|_| {
                        CodecError::InvalidData(
                            "chunk decompression worker thread panicked".to_owned(),
                        )
                    })??;
                    collected.push(res);
                }
                Ok::<Vec<Vec<u16>>, CodecError>(collected)
            })?;

            for (expected_len, tokens) in expected_lens.into_iter().zip(decoded_batch) {
                write_decoded_chunk(&mut token_writer, expected_len, &tokens, &mut total_decoded)?;
            }
            next_chunk_idx += batch_count as u64;
        }
    }

    if total_decoded != header.total_tokens {
        return Err(CodecError::InvalidData(format!(
            "decoded {total_decoded} tokens, expected {}",
            header.total_tokens
        )));
    }

    token_writer.flush()?;
    Ok(total_decoded)
}

fn read_chunk_frame<R: Read>(reader: &mut R) -> Result<(ChunkFrameHeader, Vec<u8>), CodecError> {
    let frame = ChunkFrameHeader::read_from(reader)?;
    let payload_len = usize::try_from(frame.payload_bytes).map_err(|_| {
        CodecError::InvalidData(format!(
            "chunk payload_bytes {} exceeds platform usize::MAX",
            frame.payload_bytes
        ))
    })?;
    let mut payload = vec![0u8; payload_len];
    reader.read_exact(&mut payload)?;
    Ok((frame, payload))
}

fn write_decoded_chunk<W: Write>(
    writer: &mut TokenWriter<W>,
    expected_tokens: u64,
    tokens: &[u16],
    total_decoded: &mut u64,
) -> Result<(), CodecError> {
    if tokens.len() as u64 != expected_tokens {
        return Err(CodecError::InvalidData(format!(
            "chunk decompressor returned {} tokens, expected {expected_tokens}",
            tokens.len()
        )));
    }
    writer.write_chunk(tokens)?;
    *total_decoded += expected_tokens;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;
    use tempfile::tempdir;

    #[test]
    fn chunked_header_roundtrip_above_u32_limit() {
        let total_tokens = u64::from(u32::MAX) + 123_456_789;
        let chunk_size_tokens = 1_000_000;
        let header = ChunkedHeader {
            version: CHUNKED_FORMAT_VERSION,
            flags: 0x0003,
            total_tokens,
            chunk_size_tokens,
            online_update_len: 1024,
            num_chunks: total_tokens.div_ceil(chunk_size_tokens),
        };

        let mut buf = Vec::new();
        header.write_to(&mut buf).expect("write ChunkedHeader");
        assert_eq!(buf.len(), CHUNKED_HEADER_BYTES);
        assert_eq!(&buf[0..4], &CHUNKED_MAGIC);

        let mut cursor = Cursor::new(&buf);
        let decoded = ChunkedHeader::read_from(&mut cursor).expect("read ChunkedHeader");
        assert_eq!(decoded, header);
        assert!(decoded.total_tokens > u64::from(u32::MAX));
    }

    #[test]
    fn detect_stream_format_distinguishes_tzc1_and_legacy_u32() {
        let header = ChunkedHeader {
            version: CHUNKED_FORMAT_VERSION,
            flags: 0,
            total_tokens: 10_000,
            chunk_size_tokens: 2_500,
            online_update_len: 256,
            num_chunks: 4,
        };
        let mut tzc1_bytes = Vec::new();
        header.write_to(&mut tzc1_bytes).expect("write TZC1 header");
        tzc1_bytes.extend_from_slice(&[0xAA, 0xBB]);

        let mut tzc1_cursor = Cursor::new(&tzc1_bytes);
        let detected_tzc1 = detect_stream_format(&mut tzc1_cursor).expect("detect TZC1");
        assert_eq!(detected_tzc1, StreamFormat::ChunkedV1(header));
        assert_eq!(tzc1_cursor.position(), CHUNKED_HEADER_BYTES as u64);

        let legacy_len: u32 = 987_654;
        let mut legacy_bytes = legacy_len.to_be_bytes().to_vec();
        legacy_bytes.extend_from_slice(&[0x11, 0x22, 0x33]);

        let mut legacy_cursor = Cursor::new(&legacy_bytes);
        let detected_legacy = detect_stream_format(&mut legacy_cursor).expect("detect legacy");
        assert_eq!(
            detected_legacy,
            StreamFormat::LegacyU32 {
                original_len: legacy_len
            }
        );
        assert_eq!(legacy_cursor.position(), 4);
    }

    #[test]
    fn token_reader_writer_streaming_roundtrip_partial_and_exact_chunks() {
        let tokens: Vec<u16> = (0..10_005_u32).map(|i| ((i * 37) % 65536) as u16).collect();
        let mut raw_bytes = Vec::new();
        {
            let mut writer = TokenWriter::new(&mut raw_bytes);
            // Write across uneven slices to test buffering.
            writer.write_chunk(&tokens[..3000]).expect("write slice 1");
            writer
                .write_chunk(&tokens[3000..7000])
                .expect("write slice 2");
            writer.write_chunk(&tokens[7000..]).expect("write slice 3");
            writer.flush().expect("flush writer");
        }
        assert_eq!(raw_bytes.len(), tokens.len() * 2);

        // Exact chunk boundary (2001 * 5 = 10005)
        let mut reader_exact =
            TokenReader::new(Cursor::new(&raw_bytes), raw_bytes.len() as u64).expect("new reader");
        assert_eq!(reader_exact.total_tokens(), tokens.len() as u64);
        let mut reconstructed_exact = Vec::new();
        let mut chunk_buf = Vec::new();
        loop {
            let n = reader_exact
                .read_chunk(2001, &mut chunk_buf)
                .expect("read exact");
            if n == 0 {
                break;
            }
            reconstructed_exact.extend_from_slice(&chunk_buf);
        }
        assert_eq!(reconstructed_exact, tokens);
        assert_eq!(reader_exact.remaining_tokens(), 0);

        // Partial trailing chunk (4096 * 2 + 1813 = 10005)
        let mut reader_partial =
            TokenReader::new(Cursor::new(&raw_bytes), raw_bytes.len() as u64).expect("new reader");
        let mut reconstructed_partial = Vec::new();
        loop {
            let n = reader_partial
                .read_chunk(4096, &mut chunk_buf)
                .expect("read partial");
            if n == 0 {
                break;
            }
            reconstructed_partial.extend_from_slice(&chunk_buf);
        }
        assert_eq!(reconstructed_partial, tokens);
    }

    #[test]
    fn chunked_compress_and_decompress_sequential_and_parallel() {
        let dir = tempdir().expect("create tempdir");
        let input_path = dir.path().join("input.pp");

        // 1,234 tokens across 5 chunks (256 * 4 + 210)
        let tokens: Vec<u16> = (0..1_234_u32)
            .map(|i| ((i * 131 + 7) % 65536) as u16)
            .collect();
        {
            let file = File::create(&input_path).expect("create input.pp");
            let mut writer = TokenWriter::new(file);
            writer.write_chunk(&tokens).expect("write input tokens");
            writer.flush().expect("flush input tokens");
        }

        let total_tokens = inspect_token_file_len(&input_path).expect("inspect input length");
        assert_eq!(total_tokens, tokens.len() as u64);

        let chunk_size_tokens = 256;
        let online_update_len = 64;

        for parallel in [1_usize, 4_usize] {
            let compressed_path = dir.path().join(format!("out_p{parallel}.tzc"));
            let restored_path = dir.path().join(format!("restored_p{parallel}.pp"));

            let (compressed_bytes, modeled_bits) = run_chunked_compress(
                &input_path,
                &compressed_path,
                total_tokens,
                chunk_size_tokens,
                online_update_len,
                parallel,
                |chunk_idx, chunk_tokens| {
                    // Reversible XOR framing per chunk to verify strict chunk ordering.
                    let key = (chunk_idx as u8).wrapping_mul(29).wrapping_add(11);
                    let mut payload = Vec::with_capacity(chunk_tokens.len() * 2);
                    for tok in &chunk_tokens {
                        let be = tok.to_be_bytes();
                        payload.push(be[0] ^ key);
                        payload.push(be[1] ^ key);
                    }
                    Ok(ChunkCompressOutput {
                        chunk_tokens: chunk_tokens.len() as u64,
                        payload,
                        modeled_bits: (chunk_tokens.len() as f64) * 4.5,
                    })
                },
            )
            .expect("run_chunked_compress");

            let expected_bytes = CHUNKED_HEADER_BYTES as u64
                + 5 * CHUNK_FRAME_HEADER_BYTES as u64
                + (total_tokens * 2);
            assert_eq!(compressed_bytes, expected_bytes);
            assert!((modeled_bits - (total_tokens as f64) * 4.5).abs() < 1e-6);

            let mut compressed_file = File::open(&compressed_path).expect("open compressed");
            let format = detect_stream_format(&mut compressed_file).expect("detect format");
            let header = match format {
                StreamFormat::ChunkedV1(h) => h,
                StreamFormat::LegacyU32 { .. } => panic!("expected ChunkedV1 format"),
            };
            assert_eq!(header.total_tokens, total_tokens);
            assert_eq!(header.num_chunks, 5);

            let decoded_count = run_chunked_decompress(
                &compressed_path,
                &restored_path,
                &header,
                parallel,
                |chunk_idx, expected_tokens, payload| {
                    assert_eq!(payload.len(), (expected_tokens as usize) * 2);
                    let key = (chunk_idx as u8).wrapping_mul(29).wrapping_add(11);
                    let mut out = Vec::with_capacity(expected_tokens as usize);
                    for pair in payload.chunks_exact(2) {
                        out.push(u16::from_be_bytes([pair[0] ^ key, pair[1] ^ key]));
                    }
                    Ok(out)
                },
            )
            .expect("run_chunked_decompress");

            assert_eq!(decoded_count, total_tokens);
            let orig_bytes = fs::read(&input_path).expect("read original .pp");
            let restored_bytes = fs::read(&restored_path).expect("read restored .pp");
            assert_eq!(restored_bytes, orig_bytes);
        }
    }
}
