use crate::chunk::ChunkColumn;
use crate::codec::{CodecError, PacketReader, Result, read_packet, write_packet};
use crate::protocol::{
    JoinGame, NextState, PlayerPositionAndLook, encode_animation, encode_handshake,
    encode_keep_alive, encode_login_start, encode_player_digging, encode_player_pos_look,
    encode_status_ping, encode_teleport_confirm, ids,
};
use crate::render::WorldEvent;
use std::io::ErrorKind;
use std::net::TcpStream;
use std::sync::mpsc::{Receiver, Sender};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

pub enum ClientCommand {
    Move {
        x: f64,
        y: f64,
        z: f64,
        yaw: f32,
        pitch: f32,
        on_ground: bool,
    },
    BreakBlock {
        x: i32,
        y: i32,
        z: i32,
        face: i8,
    },
}

pub fn parse_host_port(addr: &str) -> (&str, u16) {
    match addr.rsplit_once(':') {
        Some((host, port_str)) => (host, port_str.parse().unwrap_or(25565)),
        None => (addr, 25565),
    }
}

/// Pings a Minecraft 1.12.2 server (Status state) and returns `(status_json, rtt_ms)`.
pub fn ping_server(addr: &str) -> Result<(String, u128)> {
    let (host, port) = parse_host_port(addr);
    let mut stream = TcpStream::connect((host, port))?;
    stream.set_read_timeout(Some(Duration::from_secs(10)))?;
    stream.set_write_timeout(Some(Duration::from_secs(10)))?;

    let handshake = encode_handshake(host, port, NextState::Status);
    write_packet(&mut stream, ids::SB_HANDSHAKE, &handshake, None)?;
    write_packet(&mut stream, ids::SB_STATUS_REQUEST, &[], None)?;

    let (id, body) = read_packet(&mut stream, None)?;
    if id != ids::CB_STATUS_RESPONSE {
        return Err(crate::codec::CodecError::PacketTooLarge(id as usize));
    }
    let mut pr = PacketReader::new(&body);
    let json = pr.read_string(32767)?;

    let now_ms = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as i64;
    let start = std::time::Instant::now();
    write_packet(&mut stream, ids::SB_STATUS_PING, &encode_status_ping(now_ms), None)?;
    let (pong_id, _) = read_packet(&mut stream, None)?;
    let rtt = start.elapsed().as_millis();
    if pong_id == ids::CB_STATUS_PONG {
        Ok((json, rtt))
    } else {
        Ok((json, 0))
    }
}

/// Connects to an offline-mode Minecraft 1.12.2 server and runs a minimal Play loop.
pub fn connect_offline(
    addr: &str,
    username: &str,
    tx: Option<Sender<WorldEvent>>,
    cmd_rx: Option<Receiver<ClientCommand>>,
) -> Result<()> {
    let (host, port) = parse_host_port(addr);
    let mut stream = TcpStream::connect((host, port))?;
    stream.set_read_timeout(Some(Duration::from_secs(30)))?;
    stream.set_write_timeout(Some(Duration::from_secs(10)))?;

    let handshake = encode_handshake(host, port, NextState::Login);
    write_packet(&mut stream, ids::SB_HANDSHAKE, &handshake, None)?;
    write_packet(
        &mut stream,
        ids::SB_LOGIN_START,
        &encode_login_start(username),
        None,
    )?;

    let mut compression: Option<usize> = None;

    // Login phase
    loop {
        let (id, body) = read_packet(&mut stream, compression)?;
        match id {
            ids::CB_LOGIN_DISCONNECT => {
                let mut pr = PacketReader::new(&body);
                let reason = pr.read_string(32767)?;
                println!("[Login Disconnect] {reason}");
                return Ok(());
            }
            ids::CB_LOGIN_ENCRYPTION_REQUEST => {
                println!("[Login] Server requires online-mode encryption (not implemented in minimal prototype yet).");
                return Ok(());
            }
            ids::CB_LOGIN_SET_COMPRESSION => {
                let mut pr = PacketReader::new(&body);
                let threshold = pr.read_varint()?;
                compression = if threshold >= 0 {
                    Some(threshold as usize)
                } else {
                    None
                };
                println!("[Login] Compression threshold = {threshold}");
            }
            ids::CB_LOGIN_SUCCESS => {
                let mut pr = PacketReader::new(&body);
                let uuid = pr.read_string(36)?;
                let name = pr.read_string(16)?;
                println!("[Login Success] {name} ({uuid})");
                break;
            }
            other => {
                println!("[Login] Unknown packet 0x{other:02X} ({} bytes)", body.len());
            }
        }
    }

    // Play phase
    let _ = stream.set_read_timeout(Some(Duration::from_millis(20)));
    let mut chunks_received = 0usize;
    let mut has_skylight = true;
    loop {
        if let Some(rx) = &cmd_rx {
            while let Ok(cmd) = rx.try_recv() {
                match cmd {
                    ClientCommand::Move {
                        x,
                        y,
                        z,
                        yaw,
                        pitch,
                        on_ground,
                    } => {
                        let _ = write_packet(
                            &mut stream,
                            ids::SB_PLAY_PLAYER_POS_LOOK,
                            &encode_player_pos_look(x, y, z, yaw, pitch, on_ground),
                            compression,
                        );
                    }
                    ClientCommand::BreakBlock { x, y, z, face } => {
                        let _ = write_packet(
                            &mut stream,
                            ids::SB_PLAY_ANIMATION,
                            &encode_animation(0),
                            compression,
                        );
                        let _ = write_packet(
                            &mut stream,
                            ids::SB_PLAY_PLAYER_DIGGING,
                            &encode_player_digging(0, x, y, z, face),
                            compression,
                        );
                        let _ = write_packet(
                            &mut stream,
                            ids::SB_PLAY_PLAYER_DIGGING,
                            &encode_player_digging(2, x, y, z, face),
                            compression,
                        );
                    }
                }
            }
        }

        let (id, body) = match read_packet(&mut stream, compression) {
            Ok(pkt) => pkt,
            Err(CodecError::Io(ref e))
                if e.kind() == ErrorKind::WouldBlock || e.kind() == ErrorKind::TimedOut =>
            {
                continue;
            }
            Err(e) => return Err(e),
        };
        match id {
            ids::CB_PLAY_JOIN_GAME => {
                let jg = JoinGame::decode(&body)?;
                has_skylight = jg.dimension == 0;
                println!(
                    "[Play] JoinGame: entity={}, gamemode={}, dim={}, level_type={}",
                    jg.entity_id, jg.gamemode, jg.dimension, jg.level_type
                );
            }
            ids::CB_PLAY_PLAYER_POS_LOOK => {
                let pos = PlayerPositionAndLook::decode(&body)?;
                println!(
                    "[Play] Spawn/Teleport: ({:.2}, {:.2}, {:.2}) yaw={:.1} pitch={:.1} tp_id={}",
                    pos.x, pos.y, pos.z, pos.yaw, pos.pitch, pos.teleport_id
                );
                if let Some(tx) = &tx {
                    let _ = tx.send(WorldEvent::Spawn {
                        x: pos.x as f32,
                        y: pos.y as f32,
                        z: pos.z as f32,
                        yaw: pos.yaw,
                        pitch: pos.pitch,
                    });
                }
                write_packet(
                    &mut stream,
                    ids::SB_PLAY_TELEPORT_CONFIRM,
                    &encode_teleport_confirm(pos.teleport_id),
                    compression,
                )?;
            }
            ids::CB_PLAY_KEEP_ALIVE => {
                let mut pr = PacketReader::new(&body);
                let keep_alive_id = pr.read_i64()?;
                write_packet(
                    &mut stream,
                    ids::SB_PLAY_KEEP_ALIVE,
                    &encode_keep_alive(keep_alive_id),
                    compression,
                )?;
            }
            ids::CB_PLAY_CHUNK_DATA => {
                let col = ChunkColumn::decode(&body, has_skylight)?;
                chunks_received += 1;
                if chunks_received <= 5 || chunks_received % 25 == 0 {
                    println!(
                        "[Play] Chunk ({}, {}) non_air={} (total={})",
                        col.chunk_x,
                        col.chunk_z,
                        col.total_non_air(),
                        chunks_received
                    );
                }
                if let Some(tx) = &tx {
                    let _ = tx.send(WorldEvent::Chunk(col));
                }
            }
            ids::CB_PLAY_CHAT_MESSAGE => {
                let mut pr = PacketReader::new(&body);
                let json = pr.read_string(32767)?;
                let pos = pr.read_i8()?;
                println!("[Chat pos={pos}] {json}");
            }
            ids::CB_PLAY_DISCONNECT => {
                let mut pr = PacketReader::new(&body);
                let reason = pr.read_string(32767)?;
                println!("[Play Disconnect] {reason}");
                break;
            }
            _ => {}
        }
    }

    Ok(())
}
