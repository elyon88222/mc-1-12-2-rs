use crate::codec::{PacketReader, PROTOCOL_VERSION, Result, write_i64_be, write_string, write_u16_be, write_varint};

/// Next state in Handshake (`0x00`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NextState {
    Status = 1,
    Login = 2,
}

/// 1.12.2 (protocol 340) packet IDs.
pub mod ids {
    // Handshake
    pub const SB_HANDSHAKE: i32 = 0x00;

    // Status
    pub const SB_STATUS_REQUEST: i32 = 0x00;
    pub const SB_STATUS_PING: i32 = 0x01;
    pub const CB_STATUS_RESPONSE: i32 = 0x00;
    pub const CB_STATUS_PONG: i32 = 0x01;

    // Login
    pub const SB_LOGIN_START: i32 = 0x00;
    pub const CB_LOGIN_DISCONNECT: i32 = 0x00;
    pub const CB_LOGIN_ENCRYPTION_REQUEST: i32 = 0x01;
    pub const CB_LOGIN_SUCCESS: i32 = 0x02;
    pub const CB_LOGIN_SET_COMPRESSION: i32 = 0x03;

    // Play (Clientbound, 1.12.2 protocol 340)
    pub const CB_PLAY_CHAT_MESSAGE: i32 = 0x0F;
    pub const CB_PLAY_DISCONNECT: i32 = 0x1A;
    pub const CB_PLAY_KEEP_ALIVE: i32 = 0x1F;
    pub const CB_PLAY_CHUNK_DATA: i32 = 0x20;
    pub const CB_PLAY_JOIN_GAME: i32 = 0x23;
    pub const CB_PLAY_PLAYER_POS_LOOK: i32 = 0x2F;

    // Play (Serverbound, 1.12.2 protocol 340)
    pub const SB_PLAY_TELEPORT_CONFIRM: i32 = 0x00;
    pub const SB_PLAY_CHAT_MESSAGE: i32 = 0x02;
    pub const SB_PLAY_KEEP_ALIVE: i32 = 0x0B;
}

pub fn encode_handshake(host: &str, port: u16, next: NextState) -> Vec<u8> {
    let mut buf = Vec::new();
    write_varint(&mut buf, PROTOCOL_VERSION);
    write_string(&mut buf, host);
    write_u16_be(&mut buf, port);
    write_varint(&mut buf, next as i32);
    buf
}

pub fn encode_status_ping(payload: i64) -> Vec<u8> {
    let mut buf = Vec::with_capacity(8);
    write_i64_be(&mut buf, payload);
    buf
}

pub fn encode_login_start(username: &str) -> Vec<u8> {
    let mut buf = Vec::new();
    write_string(&mut buf, username);
    buf
}

pub fn encode_teleport_confirm(teleport_id: i32) -> Vec<u8> {
    let mut buf = Vec::new();
    write_varint(&mut buf, teleport_id);
    buf
}

pub fn encode_keep_alive(id: i64) -> Vec<u8> {
    let mut buf = Vec::with_capacity(8);
    write_i64_be(&mut buf, id);
    buf
}

pub fn encode_chat_message(message: &str) -> Vec<u8> {
    let mut buf = Vec::new();
    write_string(&mut buf, message);
    buf
}

#[derive(Debug, Clone, PartialEq)]
pub struct JoinGame {
    pub entity_id: i32,
    pub gamemode: u8,
    pub dimension: i32,
    pub difficulty: u8,
    pub max_players: u8,
    pub level_type: String,
    pub reduced_debug_info: bool,
}

impl JoinGame {
    pub fn decode(body: &[u8]) -> Result<Self> {
        let mut r = PacketReader::new(body);
        Ok(Self {
            entity_id: r.read_i32()?,
            gamemode: r.read_u8()?,
            dimension: r.read_i32()?,
            difficulty: r.read_u8()?,
            max_players: r.read_u8()?,
            level_type: r.read_string(16)?,
            reduced_debug_info: r.read_bool()?,
        })
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct PlayerPositionAndLook {
    pub x: f64,
    pub y: f64,
    pub z: f64,
    pub yaw: f32,
    pub pitch: f32,
    pub flags: u8,
    pub teleport_id: i32,
}

impl PlayerPositionAndLook {
    pub fn decode(body: &[u8]) -> Result<Self> {
        let mut r = PacketReader::new(body);
        Ok(Self {
            x: r.read_f64()?,
            y: r.read_f64()?,
            z: r.read_f64()?,
            yaw: r.read_f32()?,
            pitch: r.read_f32()?,
            flags: r.read_u8()?,
            teleport_id: r.read_varint()?,
        })
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct ChunkHeader {
    pub chunk_x: i32,
    pub chunk_z: i32,
    pub ground_up_continuous: bool,
    pub primary_bit_mask: i32,
    pub data_len: i32,
}

impl ChunkHeader {
    pub fn decode(body: &[u8]) -> Result<Self> {
        let mut r = PacketReader::new(body);
        Ok(Self {
            chunk_x: r.read_i32()?,
            chunk_z: r.read_i32()?,
            ground_up_continuous: r.read_bool()?,
            primary_bit_mask: r.read_varint()?,
            data_len: r.read_varint()?,
        })
    }
}
