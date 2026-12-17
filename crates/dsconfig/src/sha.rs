//! SHA-256: the game files' fingerprints. Through Windows' own provider (BCrypt) on Windows, through
//! RustCrypto's `sha2` on Linux and macOS (the processor's SHA instructions where it has them).

use std::io::Read;
use std::path::Path;
#[cfg(windows)]
use windows_sys::Win32::Security::Cryptography::{BCRYPT_HASH_HANDLE, BCRYPT_SHA256_ALG_HANDLE, BCryptCreateHash, BCryptDestroyHash, BCryptFinishHash, BCryptHashData};

/// A SHA-256 computed piece by piece (`zar`'s archives, hashed as they are written).
#[cfg(windows)]
pub struct Sha256 {
    h: BCRYPT_HASH_HANDLE,
}

// SAFETY: a BCrypt hash object is used by one thread at a time (`&mut self`).
#[cfg(windows)]
unsafe impl Send for Sha256 {}

#[cfg(windows)]
impl Sha256 {
    pub fn new() -> std::io::Result<Sha256> {
        let mut h: BCRYPT_HASH_HANDLE = std::ptr::null_mut();
        let st = unsafe { BCryptCreateHash(BCRYPT_SHA256_ALG_HANDLE, &mut h, std::ptr::null_mut(), 0, std::ptr::null(), 0, 0) };
        if st != 0 {
            return Err(std::io::Error::other(format!("BCryptCreateHash {st:#x}")));
        }
        Ok(Sha256 { h })
    }

    pub fn update(&mut self, data: &[u8]) -> std::io::Result<()> {
        for c in data.chunks(1 << 30) {
            let st = unsafe { BCryptHashData(self.h, c.as_ptr(), c.len() as u32, 0) };
            if st != 0 {
                return Err(std::io::Error::other(format!("BCryptHashData {st:#x}")));
            }
        }
        Ok(())
    }

    pub fn finish(self) -> std::io::Result<[u8; 32]> {
        let mut out = [0u8; 32];
        let st = unsafe { BCryptFinishHash(self.h, out.as_mut_ptr(), 32, 0) };
        if st != 0 {
            return Err(std::io::Error::other(format!("BCryptFinishHash {st:#x}")));
        }
        Ok(out)
    }
}

#[cfg(windows)]
impl Drop for Sha256 {
    fn drop(&mut self) {
        unsafe { BCryptDestroyHash(self.h) };
    }
}

/// A digest as 64 lowercase hex digits.
pub fn hex(digest: &[u8; 32]) -> String {
    digest.iter().map(|b| format!("{b:02x}")).collect()
}

/// The file's SHA-256 as 64 lowercase hex digits.
#[cfg(windows)]
pub fn file_sha256(path: &Path) -> std::io::Result<String> {
    let mut f = std::fs::File::open(path)?;
    let mut h: BCRYPT_HASH_HANDLE = std::ptr::null_mut();
    let st = unsafe { BCryptCreateHash(BCRYPT_SHA256_ALG_HANDLE, &mut h, std::ptr::null_mut(), 0, std::ptr::null(), 0, 0) };
    if st != 0 {
        return Err(std::io::Error::other(format!("BCryptCreateHash {st:#x}")));
    }
    let mut buf = vec![0u8; 1 << 20];
    let r = (|| {
        loop {
            let n = f.read(&mut buf)?;
            if n == 0 {
                break;
            }
            let st = unsafe { BCryptHashData(h, buf.as_ptr(), n as u32, 0) };
            if st != 0 {
                return Err(std::io::Error::other(format!("BCryptHashData {st:#x}")));
            }
        }
        let mut out = [0u8; 32];
        let st = unsafe { BCryptFinishHash(h, out.as_mut_ptr(), 32, 0) };
        if st != 0 {
            return Err(std::io::Error::other(format!("BCryptFinishHash {st:#x}")));
        }
        Ok(out.iter().map(|b| format!("{b:02x}")).collect())
    })();
    unsafe { BCryptDestroyHash(h) };
    r
}

/// A SHA-256 computed piece by piece (Linux, macOS).
#[cfg(not(windows))]
pub struct Sha256 {
    h: sha2::Sha256,
}

#[cfg(not(windows))]
impl Sha256 {
    pub fn new() -> std::io::Result<Sha256> {
        use sha2::Digest;
        Ok(Sha256 { h: sha2::Sha256::new() })
    }

    pub fn update(&mut self, data: &[u8]) -> std::io::Result<()> {
        use sha2::Digest;
        self.h.update(data);
        Ok(())
    }

    pub fn finish(self) -> std::io::Result<[u8; 32]> {
        use sha2::Digest;
        Ok(self.h.finalize().into())
    }
}

/// The file's SHA-256 as 64 lowercase hex digits (Linux, macOS).
#[cfg(not(windows))]
pub fn file_sha256(path: &Path) -> std::io::Result<String> {
    let mut f = std::fs::File::open(path)?;
    let mut h = Sha256::new()?;
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n])?;
    }
    Ok(hex(&h.finish()?))
}

#[cfg(test)]
mod tests {
    #[test]
    fn known_value() {
        let p = std::env::temp_dir().join(format!("dsconfig-sha-{}", std::process::id()));
        std::fs::write(&p, b"abc").unwrap();
        let h = super::file_sha256(&p).unwrap();
        let _ = std::fs::remove_file(&p);
        assert_eq!(h, "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    }

    #[test]
    fn piece_by_piece() {
        let mut s = super::Sha256::new().unwrap();
        s.update(b"abcdbcdecdefdefgefghfghighij").unwrap();
        s.update(b"hijkijkljklmklmnlmnomnopnopq").unwrap();
        assert_eq!(super::hex(&s.finish().unwrap()), "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1");
    }
}
