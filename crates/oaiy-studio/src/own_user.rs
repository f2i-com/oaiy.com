//! Whether the program at the other end of a connection on this computer runs as the same user as this one.
//!
//! Over loopback every user of a computer looks alike. On a desktop that is one person; on a server it is every
//! account, and a service that was broken into. The engines' control port runs the programs its settings name, so there
//! (`HostPages::control_key`) a connection of another user is asked for a key. Linux says who holds each connection, in
//! `/proc/net/tcp`; elsewhere this answers yes, as before.

use std::net::SocketAddr;

/// Whether the connection that came from `peer` to `here` is held by this program's own user.
pub fn made_it(peer: SocketAddr, here: SocketAddr) -> bool {
    // (established, and nothing else: a socket its program has closed is shown as root's, whoever's it was)
    by_own_user(peer, Some(here), "01")
}

/// Whether what listens at `at` runs as this program's own user.
pub fn listens(at: SocketAddr) -> bool {
    by_own_user(at, None, "0A")
}

#[cfg(not(target_os = "linux"))]
fn by_own_user(_: SocketAddr, _: Option<SocketAddr>, _: &str) -> bool {
    true
}

#[cfg(target_os = "linux")]
fn by_own_user(local: SocketAddr, remote: Option<SocketAddr>, state: &str) -> bool {
    use std::os::unix::fs::MetadataExt;
    let Ok(me) = std::fs::metadata("/proc/self").map(|m| m.uid()) else { return false };
    ["/proc/net/tcp", "/proc/net/tcp6"].iter().filter_map(|table| std::fs::read_to_string(table).ok()).any(|table| owner(&table, local, remote, state) == Some(me))
}

/// The user of the socket in a table of the kernel's whose own address is `local` (and whose other end is `remote`).
#[cfg(any(target_os = "linux", test))]
fn owner(table: &str, local: SocketAddr, remote: Option<SocketAddr>, state: &str) -> Option<u32> {
    let same = |a: SocketAddr, b: SocketAddr| a.port() == b.port() && a.ip().to_canonical() == b.ip().to_canonical();
    // (one that listens on every address listens at this one)
    let everywhere = |a: SocketAddr| remote.is_none() && a.ip().is_unspecified() && a.port() == local.port();
    table.lines().skip(1).find_map(|line| {
        let mut words = line.split_whitespace().skip(1);
        let (own, other, its_state) = (address(words.next()?)?, address(words.next()?)?, words.next()?);
        // (after the state: the queues, the timer, the retransmits, and then the user)
        let user = words.nth(3)?.parse().ok()?;
        (its_state == state && (same(own, local) || everywhere(own)) && remote.is_none_or(|r| same(other, r))).then_some(user)
    })
}

/// `0100007F:1EB4`: the address as 32-bit words in this computer's byte order, and the port.
#[cfg(any(target_os = "linux", test))]
fn address(text: &str) -> Option<SocketAddr> {
    let (ip, port) = text.split_once(':')?;
    let port = u16::from_str_radix(port, 16).ok()?;
    let word = |i: usize| ip.get(i * 8..i * 8 + 8).and_then(|w| u32::from_str_radix(w, 16).ok()).map(u32::to_ne_bytes);
    match ip.len() {
        8 => Some((word(0)?, port).into()),
        32 => {
            let mut all = [0u8; 16];
            for i in 0..4 {
                all[i * 4..i * 4 + 4].copy_from_slice(&word(i)?);
            }
            Some((all, port).into())
        }
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::{TcpListener, TcpStream};

    #[test]
    fn the_kernels_table_is_read_as_it_is_written() {
        if cfg!(target_endian = "big") {
            return;
        }
        let v4 = "  sl  local_address rem_address   st tx_queue rx_queue tr tm->when retrnsmt   uid  timeout inode\n\
                  \x20  0: 0100007F:1EB4 00000000:0000 0A 00000000:00000000 00:00000000 00000000   998        0 1 1 0 100 0 0 10 0\n\
                  \x20  1: 0100007F:C001 0100007F:1EB4 01 00000000:00000000 00:00000000 00000000  1000        0 2 1 0 20 4 30 10 -1\n\
                  \x20  2: 0100007F:C002 0100007F:1EB4 05 00000000:00000000 00:00000000 00000000     0        0 0 1 0 20 4 30 10 -1\n";
        let at = |s: &str| s.parse::<SocketAddr>().unwrap();
        let studio = at("127.0.0.1:7860");
        assert_eq!(owner(v4, studio, None, "0A"), Some(998));
        assert_eq!(owner(&v4.replace("0100007F:1EB4 00000000:0000 0A", "00000000:1EB4 00000000:0000 0A"), studio, None, "0A"), Some(998), "on every address");
        assert_eq!(owner(v4, at("127.0.0.1:49153"), Some(studio), "01"), Some(1000));
        assert_eq!(owner(v4, at("127.0.0.1:49154"), Some(studio), "01"), None, "a closed socket is nobody's");
        assert_eq!(owner(v4, at("127.0.0.1:49153"), Some(at("127.0.0.1:8080")), "01"), None, "another connection");
        let v6 = "head\n   0: 0000000000000000FFFF00000100007F:C001 0000000000000000FFFF00000100007F:1EB4 01 0:0 0:0 0 1000 0 2\n\
                  \x20  1: 00000000000000000000000001000000:C001 00000000000000000000000001000000:1EB4 01 0:0 0:0 0 1001 0 2\n";
        assert_eq!(owner(v6, at("127.0.0.1:49153"), Some(studio), "01"), Some(1000), "IPv4 on an IPv6 socket");
        assert_eq!(owner(v6, at("[::1]:49153"), Some(at("[::1]:7860")), "01"), Some(1001));
    }

    #[test]
    fn this_programs_own_connections_are_its_own() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let here = listener.local_addr().unwrap();
        assert!(listens(here));
        let _client = TcpStream::connect(here).unwrap();
        let (_taken, peer) = listener.accept().unwrap();
        assert!(made_it(peer, here));
        if cfg!(target_os = "linux") {
            assert!(!made_it(SocketAddr::new(peer.ip(), 1), here), "a connection nobody has");
        }
    }
}
