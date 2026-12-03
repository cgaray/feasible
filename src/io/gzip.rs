//! A small gzip (RFC 1952) / DEFLATE (RFC 1951) decoder, so that compressed
//! model files (`.mps.gz`, `.lp.gz`) can be read without dependencies or an
//! external `gzip`.

use crate::Error;

fn bad(msg: &str) -> Error {
    Error::Parse { line: 0, msg: format!("gzip: {msg}") }
}

/// Whether `data` starts with the gzip magic bytes.
pub(crate) fn is_gzip(data: &[u8]) -> bool {
    data.len() >= 2 && data[0] == 0x1f && data[1] == 0x8b
}

/// Upper bound on decompressed output size to guard against zip bombs.
const MAX_DECOMPRESSED_BYTES: usize = 512 * 1024 * 1024;

/// Decompress a gzip stream (all members, concatenated), checking each
/// member's CRC-32 and length.
pub(crate) fn decompress(data: &[u8]) -> Result<Vec<u8>, Error> {
    let mut out = Vec::with_capacity(data.len().saturating_mul(4).min(16 * 1024 * 1024));
    let mut pos = 0;
    while pos < data.len() {
        if !is_gzip(&data[pos..]) {
            // trailing zero padding is tolerated, anything else is not
            if data[pos..].iter().all(|&b| b == 0) {
                break;
            }
            return Err(bad("not a gzip stream"));
        }
        let start = out.len();
        pos = member(data, pos, &mut out)?;
        if pos + 8 > data.len() {
            return Err(bad("truncated trailer"));
        }
        let crc = u32::from_le_bytes(data[pos..pos + 4].try_into().unwrap());
        let len = u32::from_le_bytes(data[pos + 4..pos + 8].try_into().unwrap());
        pos += 8;
        if crc32(&out[start..]) != crc {
            return Err(bad("CRC mismatch"));
        }
        if (out.len() - start) as u32 != len {
            return Err(bad("length mismatch"));
        }
    }
    Ok(out)
}

/// Parse one member's header and inflate its data; returns the position of
/// the trailer.
fn member(data: &[u8], mut pos: usize, out: &mut Vec<u8>) -> Result<usize, Error> {
    const FHCRC: u8 = 2;
    const FEXTRA: u8 = 4;
    const FNAME: u8 = 8;
    const FCOMMENT: u8 = 16;
    if data.len() < pos + 10 {
        return Err(bad("truncated header"));
    }
    if data[pos + 2] != 8 {
        return Err(bad("unsupported compression method"));
    }
    let flags = data[pos + 3];
    pos += 10;
    if flags & FEXTRA != 0 {
        let n = *data.get(pos).ok_or_else(|| bad("truncated header"))? as usize
            | (*data.get(pos + 1).ok_or_else(|| bad("truncated header"))? as usize) << 8;
        pos += 2 + n;
    }
    for flag in [FNAME, FCOMMENT] {
        if flags & flag != 0 {
            while *data.get(pos).ok_or_else(|| bad("truncated header"))? != 0 {
                pos += 1;
            }
            pos += 1;
        }
    }
    if flags & FHCRC != 0 {
        pos += 2;
    }
    if pos > data.len() {
        return Err(bad("truncated header"));
    }
    let mut r = Bits { data, pos, bit: 0, nbits: 0 };
    inflate(&mut r, out)?;
    Ok(r.byte_pos())
}

/// LSB-first bit reader.
struct Bits<'a> {
    data: &'a [u8],
    pos: usize,
    bit: u64,
    nbits: u32,
}

impl Bits<'_> {
    #[inline]
    fn need(&mut self, n: u32) -> Result<(), Error> {
        while self.nbits < n {
            let b = *self.data.get(self.pos).ok_or_else(|| bad("unexpected end of data"))?;
            self.pos += 1;
            self.bit |= (b as u64) << self.nbits;
            self.nbits += 8;
        }
        Ok(())
    }

    #[inline]
    fn get(&mut self, n: u32) -> Result<u32, Error> {
        if n == 0 {
            return Ok(0);
        }
        self.need(n)?;
        let v = (self.bit & ((1u64 << n) - 1)) as u32;
        self.bit >>= n;
        self.nbits -= n;
        Ok(v)
    }

    /// Drop the bits up to the next byte boundary.
    fn align(&mut self) {
        let k = self.nbits % 8;
        self.bit >>= k;
        self.nbits -= k;
    }

    /// Position of the first byte not (even partially) consumed.
    fn byte_pos(&self) -> usize {
        self.pos - (self.nbits / 8) as usize
    }
}

/// Canonical Huffman decoding table: a code of length `l` is looked up by
/// counting codes per length (RFC 1951, 3.2.2), plus a direct table for
/// codes of up to `FAST` bits.
struct Huffman {
    count: [u16; 16],
    symbol: Vec<u16>,
    /// For every `FAST`-bit (bit-reversed) prefix: symbol << 4 | length, or
    /// 0 when the code is longer than `FAST`.
    fast: Vec<u16>,
}

const FAST: u32 = 9;

impl Huffman {
    fn new(lengths: &[u8]) -> Result<Huffman, Error> {
        let mut count = [0u16; 16];
        for &l in lengths {
            count[l as usize] += 1;
        }
        count[0] = 0;
        // over-subscribed code sets are invalid (incomplete ones are allowed)
        let mut left = 1i32;
        for &c in &count[1..] {
            left = 2 * left - c as i32;
            if left < 0 {
                return Err(bad("invalid Huffman code"));
            }
        }
        let mut offs = [0u16; 16];
        for l in 1..15 {
            offs[l + 1] = offs[l] + count[l];
        }
        let mut symbol = vec![0u16; lengths.len()];
        for (s, &l) in lengths.iter().enumerate() {
            if l != 0 {
                symbol[offs[l as usize] as usize] = s as u16;
                offs[l as usize] += 1;
            }
        }
        // direct table: walk codes in canonical order
        let mut fast = vec![0u16; 1 << FAST];
        let (mut code, mut k) = (0u32, 0usize);
        for len in 1..=FAST {
            for _ in 0..count[len as usize] {
                let sym = symbol[k];
                k += 1;
                // codes are stored MSB-first: reverse for the LSB-first reader
                let rev = code.reverse_bits() >> (32 - len);
                let mut i = rev;
                while i < 1 << FAST {
                    fast[i as usize] = sym << 4 | len as u16;
                    i += 1 << len;
                }
                code += 1;
            }
            code <<= 1;
        }
        Ok(Huffman { count, symbol, fast })
    }

    #[inline]
    fn decode(&self, r: &mut Bits) -> Result<u16, Error> {
        // fast path (the reader may hold fewer bits near the end of the data)
        let _ = r.need(FAST);
        let e = self.fast[(r.bit & ((1 << FAST) - 1)) as usize];
        if e != 0 && (e & 15) as u32 <= r.nbits {
            let len = (e & 15) as u32;
            r.bit >>= len;
            r.nbits -= len;
            return Ok(e >> 4);
        }
        // slow path: one bit at a time
        let (mut code, mut first, mut index) = (0i32, 0i32, 0i32);
        for len in 1..16 {
            code |= r.get(1)? as i32;
            let c = self.count[len] as i32;
            if code - c < first {
                return Ok(self.symbol[(index + code - first) as usize]);
            }
            index += c;
            first = (first + c) << 1;
            code <<= 1;
        }
        Err(bad("invalid Huffman code"))
    }
}

const LEN_BASE: [u16; 29] =
    [3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258];
const LEN_EXTRA: [u8; 29] = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0];
const DIST_BASE: [u16; 30] = [
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193,
    12289, 16385, 24577,
];
const DIST_EXTRA: [u8; 30] = [0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13];

fn inflate(r: &mut Bits, out: &mut Vec<u8>) -> Result<(), Error> {
    let start = out.len();
    loop {
        let last = r.get(1)?;
        match r.get(2)? {
            0 => {
                r.align();
                let len = r.get(16)?;
                let nlen = r.get(16)?;
                if len != !nlen & 0xffff {
                    return Err(bad("stored block length mismatch"));
                }
                if out.len().saturating_add(len as usize) > MAX_DECOMPRESSED_BYTES {
                    return Err(bad("decompressed output exceeds size limit"));
                }
                // the reader holds whole bytes only now
                for _ in 0..len {
                    out.push(r.get(8)? as u8);
                }
            }
            1 => {
                let mut l = [0u8; 288];
                l[..144].fill(8);
                l[144..256].fill(9);
                l[256..280].fill(7);
                l[280..].fill(8);
                let lit = Huffman::new(&l)?;
                let dist = Huffman::new(&[5u8; 30])?;
                codes(r, out, start, &lit, &dist)?;
            }
            2 => {
                let (lit, dist) = dynamic_tables(r)?;
                codes(r, out, start, &lit, &dist)?;
            }
            _ => return Err(bad("invalid block type")),
        }
        if last == 1 {
            return Ok(());
        }
    }
}

fn dynamic_tables(r: &mut Bits) -> Result<(Huffman, Huffman), Error> {
    const ORDER: [usize; 19] = [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15];
    let nlen = r.get(5)? as usize + 257;
    let ndist = r.get(5)? as usize + 1;
    let ncode = r.get(4)? as usize + 4;
    if nlen > 286 || ndist > 30 {
        return Err(bad("too many codes"));
    }
    let mut cl = [0u8; 19];
    for &k in &ORDER[..ncode] {
        cl[k] = r.get(3)? as u8;
    }
    let clh = Huffman::new(&cl)?;
    let mut lengths = vec![0u8; nlen + ndist];
    let mut i = 0;
    while i < nlen + ndist {
        let sym = clh.decode(r)?;
        let (val, rep) = match sym {
            0..=15 => (sym as u8, 1),
            16 => {
                if i == 0 {
                    return Err(bad("repeat with no previous length"));
                }
                (lengths[i - 1], 3 + r.get(2)? as usize)
            }
            17 => (0, 3 + r.get(3)? as usize),
            _ => (0, 11 + r.get(7)? as usize),
        };
        if i + rep > nlen + ndist {
            return Err(bad("too many code lengths"));
        }
        lengths[i..i + rep].fill(val);
        i += rep;
    }
    if lengths[256] == 0 {
        return Err(bad("no end-of-block code"));
    }
    Ok((Huffman::new(&lengths[..nlen])?, Huffman::new(&lengths[nlen..])?))
}

fn codes(r: &mut Bits, out: &mut Vec<u8>, start: usize, lit: &Huffman, dist: &Huffman) -> Result<(), Error> {
    loop {
        let sym = lit.decode(r)? as usize;
        if sym < 256 {
            if out.len() >= MAX_DECOMPRESSED_BYTES {
                return Err(bad("decompressed output exceeds size limit"));
            }
            out.push(sym as u8);
        } else if sym == 256 {
            return Ok(());
        } else {
            let k = sym - 257;
            if k >= 29 {
                return Err(bad("invalid length code"));
            }
            let len = LEN_BASE[k] as usize + r.get(LEN_EXTRA[k] as u32)? as usize;
            let d = dist.decode(r)? as usize;
            if d >= 30 {
                return Err(bad("invalid distance code"));
            }
            let back = DIST_BASE[d] as usize + r.get(DIST_EXTRA[d] as u32)? as usize;
            if back > out.len() - start {
                return Err(bad("distance too far back"));
            }
            if out.len().saturating_add(len) > MAX_DECOMPRESSED_BYTES {
                return Err(bad("decompressed output exceeds size limit"));
            }
            let from = out.len() - back;
            if back >= len {
                out.extend_from_within(from..from + len);
            } else {
                // overlapping copy (run-length style)
                for k in 0..len {
                    let b = out[from + k];
                    out.push(b);
                }
            }
        }
    }
}

/// CRC-32 (IEEE 802.3, reflected polynomial 0xEDB88320).
fn crc32(data: &[u8]) -> u32 {
    static TABLE: std::sync::OnceLock<[u32; 256]> = std::sync::OnceLock::new();
    let t = TABLE.get_or_init(|| {
        let mut t = [0u32; 256];
        for (i, e) in t.iter_mut().enumerate() {
            let mut c = i as u32;
            for _ in 0..8 {
                c = if c & 1 != 0 { 0xEDB8_8320 ^ (c >> 1) } else { c >> 1 };
            }
            *e = c;
        }
        t
    });
    let mut c = !0u32;
    for &b in data {
        c = t[((c ^ b as u32) & 0xff) as usize] ^ (c >> 8);
    }
    !c
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crc_of_known_string() {
        assert_eq!(crc32(b"123456789"), 0xCBF4_3926);
    }

    #[test]
    fn stored_block() {
        // gzip member with one stored block holding "hi\n"
        let mut g = vec![0x1f, 0x8b, 8, 0, 0, 0, 0, 0, 0, 3];
        g.extend([1, 3, 0, 0xfc, 0xff, b'h', b'i', b'\n']);
        g.extend(crc32(b"hi\n").to_le_bytes());
        g.extend(3u32.to_le_bytes());
        assert_eq!(decompress(&g).unwrap(), b"hi\n");
    }

    #[test]
    fn rejects_corruption() {
        let mut g = vec![0x1f, 0x8b, 8, 0, 0, 0, 0, 0, 0, 3];
        g.extend([1, 3, 0, 0xfc, 0xff, b'h', b'i', b'\n']);
        g.extend((crc32(b"hi\n") ^ 1).to_le_bytes());
        g.extend(3u32.to_le_bytes());
        assert!(decompress(&g).is_err());
    }
}
