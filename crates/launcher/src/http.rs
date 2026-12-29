//! Requests over the web, checked as the system checks them: through WinHTTP on Windows (no library of our own), through the `curl` every other system comes with there.

/// The answer's status, and for a range the first byte it holds.
pub struct Answer {
    pub status: u32,
    pub range_start: Option<u64>,
}

/// Whether `url` names this PC itself (tests only).
pub fn local(url: &str) -> bool {
    let rest = url.strip_prefix("http://").or_else(|| url.strip_prefix("https://")).unwrap_or("");
    let host = rest.split(['/', '?']).next().unwrap_or("");
    let host = host.rsplit_once(':').filter(|(h, p)| !h.is_empty() && p.chars().all(|c| c.is_ascii_digit())).map_or(host, |(h, _)| h);
    matches!(host.to_ascii_lowercase().as_str(), "127.0.0.1" | "localhost" | "[::1]")
}

#[cfg(windows)]
pub use system::get;

/// GET `url` (https, or http to this PC's own address for tests), from byte `from` on (a range) when not 0: its status code; its body goes to `sink` in pieces, with the answer.
#[cfg(not(windows))]
pub fn get(url: &str, from: u64, accept: &str, sink: &mut dyn FnMut(&Answer, &[u8]) -> Result<(), String>) -> Result<u32, String> {
    use std::io::Read;
    use std::process::{Command, Stdio};
    if !url.starts_with("https://") && !(url.starts_with("http://") && local(url)) {
        return Err(format!("{url} is not a secure address"));
    }
    // (The answer's head comes first on the same line of output: curl's own `--include`, the last of them where it was sent on.)
    let mut c = Command::new("curl");
    c.args(["--silent", "--show-error", "--include", "--suppress-connect-headers", "--connect-timeout", "15", "--speed-time", "60", "--speed-limit", "1", "--user-agent"]).arg(format!("Regaliant-launcher/{}", crate::VERSION));
    c.args(["--header", &format!("Accept: {accept}")]);
    if url.starts_with("https://") {
        c.args(["--location", "--proto", "=https", "--proto-redir", "=https"]);
    }
    if from > 0 {
        c.args(["--range", &format!("{from}-")]);
    }
    let mut child = c.arg(url).stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::piped()).spawn().map_err(|e| format!("curl, {e}"))?;
    let mut out = child.stdout.take().ok_or("curl")?;
    let (mut head, mut answer, mut buf) = (Vec::new(), None, vec![0u8; 1 << 16]);
    let mut stop = None;
    loop {
        let n = out.read(&mut buf).map_err(|e| e.to_string())?;
        if n == 0 {
            break;
        }
        let r = match &answer {
            Some(a) => sink(a, &buf[..n]),
            None => {
                head.extend_from_slice(&buf[..n]);
                // (A redirect's own head, and what little comes with it, is followed by the next one's.)
                match last_head(&head) {
                    Some((a, at)) => {
                        let r = if head.len() > at { sink(&a, &head[at..]) } else { Ok(()) };
                        answer = Some(a);
                        r
                    }
                    None => Ok(()),
                }
            }
        };
        if let Err(e) = r {
            let _ = child.kill();
            stop = Some(e);
            break;
        }
    }
    let done = child.wait_with_output().map_err(|e| e.to_string())?;
    if let Some(e) = stop {
        return Err(e);
    }
    match answer {
        Some(a) if done.status.success() => Ok(a.status),
        _ => Err(String::from_utf8_lossy(&done.stderr).trim().to_string()),
    }
}

/// The head of the answer that counts, and where its body begins: the first one that doesn't send on to another place.
#[cfg(any(test, not(windows)))]
fn last_head(b: &[u8]) -> Option<(Answer, usize)> {
    let mut from = 0;
    loop {
        // (What a redirect says itself lies before the next head.)
        from += b[from..].windows(5).position(|w| w == b"HTTP/")?;
        let end = from + b[from..].windows(4).position(|w| w == b"\r\n\r\n")? + 4;
        let head = String::from_utf8_lossy(&b[from..end]).into_owned();
        let status: u32 = head.split_whitespace().nth(1)?.parse().ok()?;
        if !(300..400).contains(&status) && status >= 200 {
            let range = head.lines().filter_map(|l| l.split_once(':')).find(|(k, _)| k.eq_ignore_ascii_case("content-range")).and_then(|(_, v)| content_range_start(v));
            return Some((Answer { status, range_start: range }, end));
        }
        from = end;
    }
}

/// The first byte of a `Content-Range: bytes <first>-<last>/<size>` header.
pub fn content_range_start(v: &str) -> Option<u64> {
    v.trim().strip_prefix("bytes ")?.split('-').next()?.trim().parse().ok()
}

#[cfg(windows)]
mod system {
    use super::{Answer, content_range_start};
    use windows_sys::Win32::Networking::WinHttp::*;

    struct H(*mut core::ffi::c_void);
    impl Drop for H {
        fn drop(&mut self) {
            if !self.0.is_null() {
                unsafe { WinHttpCloseHandle(self.0) };
            }
        }
    }

    fn failed(what: &str) -> String {
        format!("{what} failed ({})", std::io::Error::last_os_error())
    }

    /// GET `url` (https, or http to this PC's own address for tests), from byte `from` on (a
    /// range) when not 0: its status code; its body goes to `sink` in pieces, with the answer.
    pub fn get(url: &str, from: u64, accept: &str, sink: &mut dyn FnMut(&Answer, &[u8]) -> Result<(), String>) -> Result<u32, String> {
        let w = crate::sys::wide(url);
        let mut host = vec![0u16; 256];
        let mut path = vec![0u16; 4096];
        let mut extra = vec![0u16; 4096];
        let mut uc = URL_COMPONENTS {
            dwStructSize: std::mem::size_of::<URL_COMPONENTS>() as u32,
            lpszHostName: host.as_mut_ptr(),
            dwHostNameLength: host.len() as u32,
            lpszUrlPath: path.as_mut_ptr(),
            dwUrlPathLength: path.len() as u32,
            lpszExtraInfo: extra.as_mut_ptr(),
            dwExtraInfoLength: extra.len() as u32,
            ..Default::default()
        };
        if unsafe { WinHttpCrackUrl(w.as_ptr(), 0, 0, &mut uc) } == 0 {
            return Err(format!("{url} is not an address"));
        }
        let host_s = String::from_utf16_lossy(&host[..uc.dwHostNameLength as usize]);
        let secure = uc.nScheme == WINHTTP_INTERNET_SCHEME_HTTPS;
        let local = matches!(host_s.to_ascii_lowercase().as_str(), "127.0.0.1" | "localhost" | "::1" | "[::1]");
        if !secure && !(uc.nScheme == WINHTTP_INTERNET_SCHEME_HTTP && local) {
            return Err(format!("{url} is not a secure address"));
        }
        let mut object: Vec<u16> = path[..uc.dwUrlPathLength as usize].to_vec();
        object.extend_from_slice(&extra[..uc.dwExtraInfoLength as usize]);
        object.push(0);
        let host_w = crate::sys::wide(&host_s);
        unsafe {
            let agent = crate::sys::wide(&format!("Regaliant-launcher/{}", crate::VERSION));
            let s = H(WinHttpOpen(agent.as_ptr(), WINHTTP_ACCESS_TYPE_AUTOMATIC_PROXY, std::ptr::null(), std::ptr::null(), 0));
            if s.0.is_null() {
                return Err(failed("WinHttpOpen"));
            }
            WinHttpSetTimeouts(s.0, 15_000, 15_000, 30_000, 60_000);
            // (Where the line's IPv6 leads nowhere, IPv4 at once and not after every address of the other kind. Windows before 2019 doesn't know the option.)
            let yes = 1u32;
            WinHttpSetOption(s.0, WINHTTP_OPTION_IPV6_FAST_FALLBACK, &yes as *const u32 as *const _, 4);
            let c = H(WinHttpConnect(s.0, host_w.as_ptr(), uc.nPort, 0));
            if c.0.is_null() {
                return Err(failed("connecting"));
            }
            let verb = crate::sys::wide("GET");
            let r = H(WinHttpOpenRequest(c.0, verb.as_ptr(), object.as_ptr(), std::ptr::null(), std::ptr::null(), std::ptr::null(), if secure { WINHTTP_FLAG_SECURE } else { 0 }));
            if r.0.is_null() {
                return Err(failed("the request"));
            }
            if !secure {
                // (A test server's answer is not followed anywhere else.)
                let never = WINHTTP_OPTION_REDIRECT_POLICY_NEVER;
                WinHttpSetOption(r.0, WINHTTP_OPTION_REDIRECT_POLICY, &never as *const u32 as *const _, 4);
            }
            let mut headers = format!("Accept: {accept}\r\n");
            if from > 0 {
                headers += &format!("Range: bytes={from}-\r\n");
            }
            let hw = crate::sys::wide(&headers);
            WinHttpAddRequestHeaders(r.0, hw.as_ptr(), u32::MAX, WINHTTP_ADDREQ_FLAG_ADD);
            if WinHttpSendRequest(r.0, std::ptr::null(), 0, std::ptr::null(), 0, 0, 0) == 0 {
                return Err(failed("sending the request"));
            }
            if WinHttpReceiveResponse(r.0, std::ptr::null_mut()) == 0 {
                return Err(failed("the answer"));
            }
            let mut status = 0u32;
            let mut len = 4u32;
            if WinHttpQueryHeaders(r.0, WINHTTP_QUERY_STATUS_CODE | WINHTTP_QUERY_FLAG_NUMBER, std::ptr::null(), &mut status as *mut u32 as *mut _, &mut len, std::ptr::null_mut()) == 0 {
                return Err(failed("the answer's status"));
            }
            let mut range_start = None;
            if status == 206 {
                let mut buf = vec![0u16; 128];
                let mut len = (buf.len() * 2) as u32;
                if WinHttpQueryHeaders(r.0, WINHTTP_QUERY_CONTENT_RANGE, std::ptr::null(), buf.as_mut_ptr() as *mut _, &mut len, std::ptr::null_mut()) != 0 {
                    range_start = content_range_start(&String::from_utf16_lossy(&buf[..(len / 2) as usize]));
                }
            }
            let answer = Answer { status, range_start };
            let mut buf = vec![0u8; 1 << 16];
            loop {
                let mut n = 0u32;
                if WinHttpReadData(r.0, buf.as_mut_ptr() as *mut _, buf.len() as u32, &mut n) == 0 {
                    return Err(failed("reading the answer"));
                }
                if n == 0 {
                    break;
                }
                sink(&answer, &buf[..n as usize])?;
            }
            Ok(status)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn local_addresses() {
        assert!(local("http://127.0.0.1:8765/latest.json"));
        assert!(local("https://localhost/x"));
        assert!(local("http://[::1]:80/x"));
        assert!(!local("https://api.github.com/repos/x"));
        assert!(!local("https://127.0.0.1.example.com/x"));
        assert!(!local("http://evil.com/127.0.0.1"));
        assert_eq!(content_range_start("bytes 1000-1999/5000"), Some(1000));
        assert_eq!(content_range_start("bytes */5000"), None);
    }

    /// What curl writes for an address that sends on to another one, a range asked for.
    #[test]
    fn the_last_answer_counts() {
        let t = b"HTTP/2 302 \r\nlocation: x\r\n\r\nHTTP/2 206 \r\nContent-Range: bytes 5-9/10\r\n\r\nHello";
        let (a, at) = last_head(t).unwrap();
        assert_eq!((a.status, a.range_start, &t[at..]), (206, Some(5), &b"Hello"[..]));
        assert!(last_head(b"HTTP/2 302 \r\nlocation: x\r\n\r\nHTTP/2 2").is_none() && last_head(b"").is_none());
    }
}
