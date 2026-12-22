use crate::codec::{CodecError, PacketReader, Result};
use crate::protocol::ChunkHeader;

/// A single 16x16x16 chunk section in Minecraft 1.12.2.
/// Each block state is stored as `(block_id << 4) | metadata`.
#[derive(Debug, Clone)]
pub struct ChunkSection {
    /// 4096 entries indexed as `(y << 8) | (z << 4) | x`.
    pub blocks: Vec<u16>,
}

impl ChunkSection {
    #[inline]
    pub fn get_block(&self, x: usize, y: usize, z: usize) -> u16 {
        self.blocks[(y << 8) | (z << 4) | x]
    }

    #[inline]
    pub fn block_id(state: u16) -> u16 {
        state >> 4
    }

    #[inline]
    pub fn block_meta(state: u16) -> u8 {
        (state & 0x0F) as u8
    }

    pub fn non_air_count(&self) -> usize {
        self.blocks.iter().filter(|&&b| b != 0).count()
    }
}

/// A 16x256x16 chunk column (up to 16 vertical sections).
#[derive(Debug, Clone)]
pub struct ChunkColumn {
    pub chunk_x: i32,
    pub chunk_z: i32,
    pub sections: [Option<ChunkSection>; 16],
    pub biomes: Option<[u8; 256]>,
}

impl ChunkColumn {
    /// Decodes a `0x20` Chunk Data packet body (1.12.2 format).
    /// `has_skylight` should be `true` for the Overworld (`dimension == 0`).
    pub fn decode(body: &[u8], has_skylight: bool) -> Result<Self> {
        let hdr = ChunkHeader::decode(body)?;
        let mut r = PacketReader::new(body);
        // Skip header fields already parsed by ChunkHeader::decode
        let _ = r.read_i32()?; // chunk_x
        let _ = r.read_i32()?; // chunk_z
        let _ = r.read_bool()?; // ground_up_continuous
        let _ = r.read_varint()?; // primary_bit_mask
        let data_len = r.read_varint()?;
        if data_len < 0 {
            return Err(CodecError::PacketTooLarge(0));
        }
        let data_bytes = r.read_bytes(data_len as usize)?;
        let mut dr = PacketReader::new(data_bytes);

        let mut sections: [Option<ChunkSection>; 16] = Default::default();
        for section_y in 0..16 {
            if (hdr.primary_bit_mask & (1 << section_y)) == 0 {
                continue;
            }
            sections[section_y] = Some(decode_section(&mut dr, has_skylight)?);
        }

        let biomes = if hdr.ground_up_continuous && dr.remaining() >= 256 {
            let b = dr.read_bytes(256)?;
            let mut arr = [0u8; 256];
            arr.copy_from_slice(b);
            Some(arr)
        } else {
            None
        };

        Ok(Self {
            chunk_x: hdr.chunk_x,
            chunk_z: hdr.chunk_z,
            sections,
            biomes,
        })
    }

    pub fn total_non_air(&self) -> usize {
        self.sections
            .iter()
            .filter_map(|s| s.as_ref())
            .map(ChunkSection::non_air_count)
            .sum()
    }
}

fn decode_section(r: &mut PacketReader<'_>, has_skylight: bool) -> Result<ChunkSection> {
    let raw_bpb = r.read_u8()?;
    let bits_per_block = if raw_bpb < 4 { 4 } else { raw_bpb };
    let use_global_palette = raw_bpb >= 9;

    let palette = if use_global_palette {
        Vec::new()
    } else {
        let palette_len = r.read_varint()?;
        if palette_len < 0 || palette_len > 4096 {
            return Err(CodecError::PacketTooLarge(palette_len.max(0) as usize));
        }
        let mut p = Vec::with_capacity(palette_len as usize);
        for _ in 0..palette_len {
            p.push(r.read_varint()? as u16);
        }
        p
    };

    let data_array_len = r.read_varint()?;
    if data_array_len < 0 || data_array_len > 4096 {
        return Err(CodecError::PacketTooLarge(data_array_len.max(0) as usize));
    }
    let mut longs = Vec::with_capacity(data_array_len as usize);
    for _ in 0..data_array_len {
        longs.push(r.read_i64()? as u64);
    }

    let bpb = bits_per_block as usize;
    let mask = (1u64 << bpb) - 1;
    let mut blocks = Vec::with_capacity(4096);

    // In 1.12.2, bit-packed entries can span across consecutive u64s.
    for i in 0..4096 {
        let bit_index = i * bpb;
        let start_long = bit_index / 64;
        let start_offset = bit_index % 64;

        let mut value = (longs.get(start_long).copied().unwrap_or(0) >> start_offset) & mask;
        let end_offset = start_offset + bpb;
        if end_offset > 64 {
            let next = longs.get(start_long + 1).copied().unwrap_or(0);
            value |= (next << (64 - start_offset)) & mask;
        }

        let state = if use_global_palette {
            value as u16
        } else {
            palette.get(value as usize).copied().unwrap_or(0)
        };
        blocks.push(state);
    }

    // Skip block light (2048 bytes) and optional sky light (2048 bytes).
    let _block_light = r.read_bytes(2048)?;
    if has_skylight {
        let _sky_light = r.read_bytes(2048)?;
    }

    Ok(ChunkSection { blocks })
}
