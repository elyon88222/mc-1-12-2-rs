use flate2::Compression;
use flate2::read::ZlibDecoder;
use flate2::write::ZlibEncoder;
use std::io::{self, Read, Write};

/// Minecraft 1.12.2 protocol version.
pub const PROTOCOL_VERSION: i32 = 340;

#[derive(Debug)]
pub enum CodecError {
    Io(io::Error),
    VarIntTooBig,
    VarLongTooBig,
    InvalidUtf8,
    StringTooLong { len: usize, max: usize },
    PacketTooLarge(usize),
    UnexpectedEof,
}

impl From<io::Error> for CodecError {
    fn from(e: io::Error) -> Self {
        Self::Io(e)
    }
}

impl std::fmt::Display for CodecError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Io(e) => write!(f, "I/O error: {e}"),
            Self::VarIntTooBig => write!(f, "VarInt is bigger than 5 bytes"),
            Self::VarLongTooBig => write!(f, "VarLong is bigger than 10 bytes"),
            Self::InvalidUtf8 => write!(f, "invalid UTF-8 string"),
            Self::StringTooLong { len, max } => {
                write!(f, "string length {len} exceeds max {max}")
            }
            Self::PacketTooLarge(len) => write!(f, "packet length {len} is invalid or too large"),
            Self::UnexpectedEof => write!(f, "unexpected end of packet buffer"),
        }
    }
}

impl std::error::Error for CodecError {}

pub type Result<T> = std::result::Result<T, CodecError>;

/// Reads a Minecraft VarInt from a blocking `Read` stream.
pub fn read_varint_stream<R: Read>(reader: &mut R) -> Result<i32> {
    let mut num_read = 0u32;
    let mut result = 0i32;
    let mut byte = [0u8; 1];

    loop {
        reader.read_exact(&mut byte)?;
        let value = (byte[0] & 0b0111_1111) as i32;
        result |= value << (7 * num_read);
        num_read += 1;
        if num_read > 5 {
            return Err(CodecError::VarIntTooBig);
        }
        if (byte[0] & 0b1000_0000) == 0 {
            break;
        }
    }
    Ok(result)
}

/// Writes a Minecraft VarInt into a `Vec<u8>`.
pub fn write_varint(buf: &mut Vec<u8>, mut value: i32) {
    let mut uval = value as u32;
    loop {
        let mut temp = (uval & 0b0111_1111) as u8;
        uval >>= 7;
        if uval != 0 {
            temp |= 0b1000_0000;
        }
        buf.push(temp);
        if uval == 0 {
            break;
        }
        value = uval as i32;
        let _ = value;
    }
}

pub fn write_string(buf: &mut Vec<u8>, s: &str) {
    write_varint(buf, s.len() as i32);
    buf.extend_from_slice(s.as_bytes());
}

pub fn write_u16_be(buf: &mut Vec<u8>, v: u16) {
    buf.extend_from_slice(&v.to_be_bytes());
}

pub fn write_i64_be(buf: &mut Vec<u8>, v: i64) {
    buf.extend_from_slice(&v.to_be_bytes());
}

/// Cursor-based reader over an uncompressed packet payload.
pub struct PacketReader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> PacketReader<'a> {
    pub fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    pub fn remaining(&self) -> usize {
        self.data.len().saturating_sub(self.pos)
    }

    pub fn read_bytes(&mut self, len: usize) -> Result<&'a [u8]> {
        if self.pos + len > self.data.len() {
            return Err(CodecError::UnexpectedEof);
        }
        let slice = &self.data[self.pos..self.pos + len];
        self.pos += len;
        Ok(slice)
    }

    pub fn read_u8(&mut self) -> Result<u8> {
        Ok(self.read_bytes(1)?[0])
    }

    pub fn read_i8(&mut self) -> Result<i8> {
        Ok(self.read_u8()? as i8)
    }

    pub fn read_bool(&mut self) -> Result<bool> {
        Ok(self.read_u8()? != 0)
    }

    pub fn read_i32(&mut self) -> Result<i32> {
        let b: [u8; 4] = self.read_bytes(4)?.try_into().unwrap();
        Ok(i32::from_be_bytes(b))
    }

    pub fn read_i64(&mut self) -> Result<i64> {
        let b: [u8; 8] = self.read_bytes(8)?.try_into().unwrap();
        Ok(i64::from_be_bytes(b))
    }

    pub fn read_f32(&mut self) -> Result<f32> {
        let b: [u8; 4] = self.read_bytes(4)?.try_into().unwrap();
        Ok(f32::from_be_bytes(b))
    }

    pub fn read_f64(&mut self) -> Result<f64> {
        let b: [u8; 8] = self.read_bytes(8)?.try_into().unwrap();
        Ok(f64::from_be_bytes(b))
    }

    pub fn read_varint(&mut self) -> Result<i32> {
        let mut num_read = 0u32;
        let mut result = 0i32;
        loop {
            let byte = self.read_u8()?;
            let value = (byte & 0b0111_1111) as i32;
            result |= value << (7 * num_read);
            num_read += 1;
            if num_read > 5 {
                return Err(CodecError::VarIntTooBig);
            }
            if (byte & 0b1000_0000) == 0 {
                break;
            }
        }
        Ok(result)
    }

    pub fn read_varlong(&mut self) -> Result<i64> {
        let mut num_read = 0u32;
        let mut result = 0i64;
        loop {
            let byte = self.read_u8()?;
            let value = (byte & 0b0111_1111) as i64;
            result |= value << (7 * num_read);
            num_read += 1;
            if num_read > 10 {
                return Err(CodecError::VarLongTooBig);
            }
            if (byte & 0b1000_0000) == 0 {
                break;
            }
        }
        Ok(result)
    }

    pub fn read_string(&mut self, max_chars: usize) -> Result<String> {
        let len = self.read_varint()?;
        if len < 0 {
            return Err(CodecError::PacketTooLarge(0));
        }
        let len = len as usize;
        // UTF-8 can be up to 4 bytes per char in Minecraft's check.
        if len > max_chars * 4 {
            return Err(CodecError::StringTooLong {
                len,
                max: max_chars * 4,
            });
        }
        let bytes = self.read_bytes(len)?;
        std::str::from_utf8(bytes)
            .map(|s| s.to_owned())
            .map_err(|_| CodecError::InvalidUtf8)
    }
}

/// Frames and sends a packet (id + body), applying Zlib compression if `compression_threshold` is set.
pub fn write_packet<W: Write>(
    writer: &mut W,
    packet_id: i32,
    body: &[u8],
    compression_threshold: Option<usize>,
) -> Result<()> {
    let mut raw = Vec::with_capacity(5 + body.len());
    write_varint(&mut raw, packet_id);
    raw.extend_from_slice(body);

    let mut frame = Vec::new();
    match compression_threshold {
        None => {
            write_varint(&mut frame, raw.len() as i32);
            frame.extend_from_slice(&raw);
        }
        Some(threshold) => {
            if raw.len() >= threshold {
                let mut encoder = ZlibEncoder::new(Vec::new(), Compression::default());
                encoder.write_all(&raw)?;
                let compressed = encoder.finish()?;

                let mut payload = Vec::with_capacity(5 + compressed.len());
                write_varint(&mut payload, raw.len() as i32);
                payload.extend_from_slice(&compressed);

                write_varint(&mut frame, payload.len() as i32);
                frame.extend_from_slice(&payload);
            } else {
                let mut payload = Vec::with_capacity(1 + raw.len());
                write_varint(&mut payload, 0);
                payload.extend_from_slice(&raw);

                write_varint(&mut frame, payload.len() as i32);
                frame.extend_from_slice(&payload);
            }
        }
    }

    writer.write_all(&frame)?;
    writer.flush()?;
    Ok(())
}

/// Reads a single framed packet, returning `(packet_id, body_bytes)`.
pub fn read_packet<R: Read>(
    reader: &mut R,
    compression_threshold: Option<usize>,
) -> Result<(i32, Vec<u8>)> {
    let packet_len = read_varint_stream(reader)?;
    if packet_len <= 0 || packet_len > 8 * 1024 * 1024 {
        return Err(CodecError::PacketTooLarge(packet_len.max(0) as usize));
    }
    let mut buf = vec![0u8; packet_len as usize];
    reader.read_exact(&mut buf)?;

    let raw = match compression_threshold {
        None => buf,
        Some(_) => {
            let mut pr = PacketReader::new(&buf);
            let data_len = pr.read_varint()?;
            if data_len == 0 {
                pr.read_bytes(pr.remaining())?.to_vec()
            } else {
                if data_len < 0 || data_len > 16 * 1024 * 1024 {
                    return Err(CodecError::PacketTooLarge(data_len.max(0) as usize));
                }
                let compressed = pr.read_bytes(pr.remaining())?;
                let mut decoder = ZlibDecoder::new(compressed);
                let mut out = Vec::with_capacity(data_len as usize);
                decoder.read_to_end(&mut out)?;
                out
            }
        }
    };

    let mut pr = PacketReader::new(&raw);
    let packet_id = pr.read_varint()?;
    let body = pr.read_bytes(pr.remaining())?.to_vec();
    Ok((packet_id, body))
}
