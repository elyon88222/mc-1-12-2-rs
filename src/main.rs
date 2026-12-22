mod chunk;
mod client;
mod codec;
mod protocol;
mod render;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        eprintln!("Usage:");
        eprintln!("  {} ping <host[:port]>", args[0]);
        eprintln!("  {} join <host[:port]> <username>", args[0]);
        std::process::exit(2);
    }

    match args[1].as_str() {
        "ping" => match client::ping_server(&args[2]) {
            Ok((json, rtt)) => {
                println!("RTT: {rtt} ms");
                println!("{json}");
            }
            Err(e) => {
                eprintln!("Ping failed: {e}");
                std::process::exit(1);
            }
        },
        "join" => {
            let addr = args[2].clone();
            let username = args
                .get(3)
                .cloned()
                .unwrap_or_else(|| "RustPlayer".to_string());
            let (tx, rx) = std::sync::mpsc::channel();
            let (cmd_tx, cmd_rx) = std::sync::mpsc::channel();
            std::thread::spawn(move || {
                if let Err(e) = client::connect_offline(&addr, &username, Some(tx), Some(cmd_rx)) {
                    eprintln!("Connection failed: {e}");
                }
            });
            render::run_window(rx, cmd_tx);
        }
        other => {
            eprintln!("Unknown command: {other}");
            std::process::exit(2);
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::codec::{PacketReader, PROTOCOL_VERSION, read_packet, write_packet, write_varint};
    use crate::protocol::{JoinGame, NextState, PlayerPositionAndLook, encode_handshake};
    use std::io::Cursor;

    #[test]
    fn varint_roundtrip() {
        for &val in &[0, 1, 127, 128, 340, 25565, 2_097_151, -1, i32::MAX, i32::MIN] {
            let mut buf = Vec::new();
            write_varint(&mut buf, val);
            let mut r = PacketReader::new(&buf);
            assert_eq!(r.read_varint().unwrap(), val);
            assert_eq!(r.remaining(), 0);
        }
    }

    #[test]
    fn packet_framing_uncompressed_and_compressed() {
        let payload = vec![0x42; 512];
        for threshold in [None, Some(256), Some(1024)] {
            let mut wire = Vec::new();
            write_packet(&mut wire, 0x23, &payload, threshold).unwrap();
            let mut cursor = Cursor::new(wire);
            let (id, body) = read_packet(&mut cursor, threshold).unwrap();
            assert_eq!(id, 0x23);
            assert_eq!(body, payload);
        }
    }

    #[test]
    fn handshake_1_12_2_encodes_protocol_340() {
        let data = encode_handshake("localhost", 25565, NextState::Login);
        let mut r = PacketReader::new(&data);
        assert_eq!(r.read_varint().unwrap(), PROTOCOL_VERSION);
        assert_eq!(r.read_string(255).unwrap(), "localhost");
        let port_bytes = r.read_bytes(2).unwrap();
        assert_eq!(u16::from_be_bytes([port_bytes[0], port_bytes[1]]), 25565);
        assert_eq!(r.read_varint().unwrap(), 2);
        assert_eq!(r.remaining(), 0);
    }

    #[test]
    fn join_game_and_pos_look_decode() {
        let mut jg_bytes = Vec::new();
        jg_bytes.extend_from_slice(&42i32.to_be_bytes());
        jg_bytes.push(0); // survival
        jg_bytes.extend_from_slice(&0i32.to_be_bytes()); // overworld
        jg_bytes.push(2); // normal
        jg_bytes.push(20); // max players
        crate::codec::write_string(&mut jg_bytes, "default");
        jg_bytes.push(0); // reduced debug info

        let jg = JoinGame::decode(&jg_bytes).unwrap();
        assert_eq!(jg.entity_id, 42);
        assert_eq!(jg.level_type, "default");

        let mut pos_bytes = Vec::new();
        pos_bytes.extend_from_slice(&10.5f64.to_be_bytes());
        pos_bytes.extend_from_slice(&64.0f64.to_be_bytes());
        pos_bytes.extend_from_slice(&(-3.25f64).to_be_bytes());
        pos_bytes.extend_from_slice(&90.0f32.to_be_bytes());
        pos_bytes.extend_from_slice(&0.0f32.to_be_bytes());
        pos_bytes.push(0);
        write_varint(&mut pos_bytes, 7);

        let pos = PlayerPositionAndLook::decode(&pos_bytes).unwrap();
        assert_eq!(pos.x, 10.5);
        assert_eq!(pos.y, 64.0);
        assert_eq!(pos.teleport_id, 7);
    }

    #[test]
    fn chunk_column_decode_paletted_section() {
        use crate::chunk::{ChunkColumn, ChunkSection};

        // Build one section with bits_per_block = 4, palette = [0 (air), (1 << 4) | 0 (stone)]
        let mut section_data = Vec::new();
        section_data.push(4); // bits_per_block = 4
        write_varint(&mut section_data, 2); // palette len
        write_varint(&mut section_data, 0); // palette[0] = air
        write_varint(&mut section_data, 1 << 4); // palette[1] = stone (id=1, meta=0)

        // 4096 blocks * 4 bits = 16384 bits = 256 u64s
        write_varint(&mut section_data, 256);
        let mut longs = vec![0u64; 256];
        // Set block at (0, 0, 0) -> index 0 -> palette index 1 (stone)
        longs[0] |= 1;
        // Set block at (1, 0, 0) -> index 1 -> palette index 1 (stone)
        longs[0] |= 1 << 4;
        for l in longs {
            section_data.extend_from_slice(&(l as i64).to_be_bytes());
        }
        // 2048 bytes block light + 2048 bytes sky light
        section_data.extend(std::iter::repeat_n(0xFFu8, 4096));

        // Biomes (256 bytes)
        let mut full_data = section_data;
        full_data.extend(std::iter::repeat_n(1u8, 256)); // plains

        let mut body = Vec::new();
        body.extend_from_slice(&3i32.to_be_bytes()); // chunk_x = 3
        body.extend_from_slice(&(-2i32).to_be_bytes()); // chunk_z = -2
        body.push(1); // ground_up_continuous = true
        write_varint(&mut body, 1); // primary_bit_mask = section 0 only
        write_varint(&mut body, full_data.len() as i32);
        body.extend_from_slice(&full_data);

        let col = ChunkColumn::decode(&body, true).unwrap();
        assert_eq!(col.chunk_x, 3);
        assert_eq!(col.chunk_z, -2);
        assert_eq!(col.total_non_air(), 2);
        let sec = col.sections[0].as_ref().unwrap();
        assert_eq!(ChunkSection::block_id(sec.get_block(0, 0, 0)), 1);
        assert_eq!(ChunkSection::block_id(sec.get_block(1, 0, 0)), 1);
        assert_eq!(sec.get_block(2, 0, 0), 0);
        assert_eq!(col.biomes.unwrap()[0], 1);
    }
}
