use super::*;

fn translate_sol_opt(level: i32, optname: i32) -> Option<(c_int, c_int)> {
    const WIN_SOL_SOCKET: i32 = 0xFFFF;
    if level == WIN_SOL_SOCKET {
        let opt = match optname {
            0x0004 => libc::SO_REUSEADDR,
            0x0008 => libc::SO_KEEPALIVE,
            0x0020 => libc::SO_BROADCAST,
            0x0080 => libc::SO_LINGER,
            0x1001 => libc::SO_SNDBUF,
            0x1002 => libc::SO_RCVBUF,
            0x1005 => libc::SO_SNDTIMEO,
            0x1006 => libc::SO_RCVTIMEO,
            0x1007 => libc::SO_ERROR,
            0x1008 => libc::SO_TYPE,
            _ => return None,
        };
        Some((libc::SOL_SOCKET, opt))
    } else if level == libc::IPPROTO_TCP && optname == 1 {
        Some((libc::IPPROTO_TCP, libc::TCP_NODELAY))
    } else {
        Some((level, optname))
    }
}

unsafe extern "win64" fn wsa_startup(version: u16, data: *mut WinWsaData) -> i32 {
    if !data.is_null() {
        unsafe {
            ptr::write_bytes(data.cast::<u8>(), 0, std::mem::size_of::<WinWsaData>());
            (*data).w_version = version;
            (*data).w_high_version = 0x0202;
        }
    }
    set_wsa_error(0);
    0
}

unsafe extern "win64" fn wsa_cleanup() -> i32 {
    0
}

unsafe extern "win64" fn wsa_get_last_error() -> i32 {
    WSA_LAST_ERROR.with(Cell::get)
}

unsafe extern "win64" fn wsa_set_last_error(err: i32) {
    set_wsa_error(err);
}

unsafe extern "win64" fn ws_socket(af: i32, sock_type: i32, protocol: i32) -> usize {
    let linux_af = match af {
        2 => libc::AF_INET,
        23 => libc::AF_INET6,
        _ => af,
    };
    let fd = unsafe { libc::socket(linux_af, sock_type | libc::SOCK_CLOEXEC, protocol) };
    if fd < 0 {
        capture_posix_wsa_error();
        INVALID_SOCKET
    } else {
        fd as usize
    }
}

unsafe extern "win64" fn ws_closesocket(s: usize) -> i32 {
    if s == INVALID_SOCKET {
        set_wsa_error(WSAENOTSOCK);
        return SOCKET_ERROR;
    }
    if unsafe { libc::close(s as c_int) } < 0 {
        capture_posix_wsa_error();
        SOCKET_ERROR
    } else {
        0
    }
}

unsafe extern "win64" fn ws_bind(s: usize, name: *const libc::sockaddr, namelen: i32) -> i32 {
    if !is_loopback_sockaddr(name, namelen) {
        set_wsa_error(WSAEACCES);
        return SOCKET_ERROR;
    }
    if unsafe { libc::bind(s as c_int, name, namelen as libc::socklen_t) } < 0 {
        capture_posix_wsa_error();
        SOCKET_ERROR
    } else {
        0
    }
}

unsafe extern "win64" fn ws_listen(s: usize, backlog: i32) -> i32 {
    if unsafe { libc::listen(s as c_int, backlog) } < 0 {
        capture_posix_wsa_error();
        SOCKET_ERROR
    } else {
        0
    }
}

unsafe extern "win64" fn ws_accept(
    s: usize,
    addr: *mut libc::sockaddr,
    addrlen: *mut i32,
) -> usize {
    let mut len = if addrlen.is_null() {
        0
    } else {
        unsafe { *addrlen as libc::socklen_t }
    };
    let len_ptr = if addrlen.is_null() {
        ptr::null_mut()
    } else {
        &mut len
    };
    let fd = unsafe { libc::accept(s as c_int, addr, len_ptr) };
    if !addrlen.is_null() {
        unsafe { *addrlen = len as i32 };
    }
    if fd < 0 {
        capture_posix_wsa_error();
        INVALID_SOCKET
    } else {
        fd as usize
    }
}

unsafe extern "win64" fn ws_connect(s: usize, name: *const libc::sockaddr, namelen: i32) -> i32 {
    if !is_loopback_sockaddr(name, namelen) {
        set_wsa_error(WSAEHOSTUNREACH);
        return SOCKET_ERROR;
    }
    if unsafe { libc::connect(s as c_int, name, namelen as libc::socklen_t) } < 0 {
        capture_posix_wsa_error();
        SOCKET_ERROR
    } else {
        0
    }
}

unsafe extern "win64" fn ws_send(s: usize, buf: *const c_char, len: i32, flags: i32) -> i32 {
    let r = unsafe {
        libc::send(
            s as c_int,
            buf.cast(),
            len.max(0) as usize,
            flags | libc::MSG_NOSIGNAL,
        )
    };
    if r < 0 {
        capture_posix_wsa_error();
        SOCKET_ERROR
    } else {
        r as i32
    }
}

unsafe extern "win64" fn ws_recv(s: usize, buf: *mut c_char, len: i32, flags: i32) -> i32 {
    let r = unsafe { libc::recv(s as c_int, buf.cast(), len.max(0) as usize, flags) };
    if r < 0 {
        capture_posix_wsa_error();
        SOCKET_ERROR
    } else {
        r as i32
    }
}

unsafe extern "win64" fn ws_sendto(
    s: usize,
    buf: *const c_char,
    len: i32,
    flags: i32,
    to: *const libc::sockaddr,
    tolen: i32,
) -> i32 {
    if !to.is_null() && !is_loopback_sockaddr(to, tolen) {
        set_wsa_error(WSAEHOSTUNREACH);
        return SOCKET_ERROR;
    }
    let r = unsafe {
        libc::sendto(
            s as c_int,
            buf.cast(),
            len.max(0) as usize,
            flags | libc::MSG_NOSIGNAL,
            to,
            tolen as libc::socklen_t,
        )
    };
    if r < 0 {
        capture_posix_wsa_error();
        SOCKET_ERROR
    } else {
        r as i32
    }
}

unsafe extern "win64" fn ws_recvfrom(
    s: usize,
    buf: *mut c_char,
    len: i32,
    flags: i32,
    from: *mut libc::sockaddr,
    fromlen: *mut i32,
) -> i32 {
    let mut flen = if fromlen.is_null() {
        0
    } else {
        unsafe { *fromlen as libc::socklen_t }
    };
    let flen_ptr = if fromlen.is_null() {
        ptr::null_mut()
    } else {
        &mut flen
    };
    let r = unsafe {
        libc::recvfrom(
            s as c_int,
            buf.cast(),
            len.max(0) as usize,
            flags,
            from,
            flen_ptr,
        )
    };
    if !fromlen.is_null() {
        unsafe { *fromlen = flen as i32 };
    }
    if r < 0 {
        capture_posix_wsa_error();
        SOCKET_ERROR
    } else {
        r as i32
    }
}

unsafe extern "win64" fn ws_shutdown(s: usize, how: i32) -> i32 {
    if unsafe { libc::shutdown(s as c_int, how) } < 0 {
        capture_posix_wsa_error();
        SOCKET_ERROR
    } else {
        0
    }
}

unsafe extern "win64" fn ws_setsockopt(
    s: usize,
    level: i32,
    optname: i32,
    optval: *const c_char,
    optlen: i32,
) -> i32 {
    let Some((lvl, opt)) = translate_sol_opt(level, optname) else {
        return 0;
    };
    if unsafe {
        libc::setsockopt(
            s as c_int,
            lvl,
            opt,
            optval.cast(),
            optlen as libc::socklen_t,
        )
    } < 0
    {
        capture_posix_wsa_error();
        SOCKET_ERROR
    } else {
        0
    }
}

unsafe extern "win64" fn ws_getsockopt(
    s: usize,
    level: i32,
    optname: i32,
    optval: *mut c_char,
    optlen: *mut i32,
) -> i32 {
    let Some((lvl, opt)) = translate_sol_opt(level, optname) else {
        return 0;
    };
    let mut len = if optlen.is_null() {
        0
    } else {
        unsafe { *optlen as libc::socklen_t }
    };
    let r = unsafe { libc::getsockopt(s as c_int, lvl, opt, optval.cast(), &mut len) };
    if !optlen.is_null() {
        unsafe { *optlen = len as i32 };
    }
    if r < 0 {
        capture_posix_wsa_error();
        SOCKET_ERROR
    } else {
        0
    }
}

unsafe extern "win64" fn ws_ioctlsocket(s: usize, cmd: i32, argp: *mut u32) -> i32 {
    const FIONBIO: i32 = 0x8004_667Eu32 as i32;
    const FIONREAD: i32 = 0x4004_667F;
    if argp.is_null() {
        set_wsa_error(WSAEFAULT);
        return SOCKET_ERROR;
    }
    if cmd == FIONBIO {
        let nonblock = unsafe { *argp } != 0;
        let flags = unsafe { libc::fcntl(s as c_int, libc::F_GETFL, 0) };
        if flags < 0 {
            capture_posix_wsa_error();
            return SOCKET_ERROR;
        }
        let next = if nonblock {
            flags | libc::O_NONBLOCK
        } else {
            flags & !libc::O_NONBLOCK
        };
        if unsafe { libc::fcntl(s as c_int, libc::F_SETFL, next) } < 0 {
            capture_posix_wsa_error();
            return SOCKET_ERROR;
        }
        return 0;
    }
    if cmd == FIONREAD {
        let mut avail: c_int = 0;
        if unsafe { libc::ioctl(s as c_int, libc::FIONREAD, &mut avail) } < 0 {
            capture_posix_wsa_error();
            return SOCKET_ERROR;
        }
        unsafe { *argp = avail.max(0) as u32 };
        return 0;
    }
    0
}

unsafe extern "win64" fn ws_getsockname(
    s: usize,
    name: *mut libc::sockaddr,
    namelen: *mut i32,
) -> i32 {
    let mut len = if namelen.is_null() {
        0
    } else {
        unsafe { *namelen as libc::socklen_t }
    };
    let r = unsafe { libc::getsockname(s as c_int, name, &mut len) };
    if !namelen.is_null() {
        unsafe { *namelen = len as i32 };
    }
    if r < 0 {
        capture_posix_wsa_error();
        SOCKET_ERROR
    } else {
        0
    }
}

unsafe extern "win64" fn ws_getpeername(
    s: usize,
    name: *mut libc::sockaddr,
    namelen: *mut i32,
) -> i32 {
    let mut len = if namelen.is_null() {
        0
    } else {
        unsafe { *namelen as libc::socklen_t }
    };
    let r = unsafe { libc::getpeername(s as c_int, name, &mut len) };
    if !namelen.is_null() {
        unsafe { *namelen = len as i32 };
    }
    if r < 0 {
        capture_posix_wsa_error();
        SOCKET_ERROR
    } else {
        0
    }
}

unsafe extern "win64" fn ws_select(
    _nfds: i32,
    readfds: *mut WinFdSet,
    writefds: *mut WinFdSet,
    exceptfds: *mut WinFdSet,
    timeout: *const WinTimeval,
) -> i32 {
    let mut max_fd: c_int = -1;
    let mut rset: libc::fd_set = unsafe { std::mem::zeroed() };
    let mut wset: libc::fd_set = unsafe { std::mem::zeroed() };
    let mut eset: libc::fd_set = unsafe { std::mem::zeroed() };

    let populate = |src: *mut WinFdSet, dst: &mut libc::fd_set, max_fd: &mut c_int| -> bool {
        if src.is_null() {
            return false;
        }
        unsafe { libc::FD_ZERO(dst) };
        let count = unsafe { (*src).fd_count }.min(64) as usize;
        for i in 0..count {
            let fd = unsafe { (*src).fd_array[i] as c_int };
            if (0..libc::FD_SETSIZE as c_int).contains(&fd) {
                unsafe { libc::FD_SET(fd, dst) };
                if fd > *max_fd {
                    *max_fd = fd;
                }
            }
        }
        true
    };

    let has_r = populate(readfds, &mut rset, &mut max_fd);
    let has_w = populate(writefds, &mut wset, &mut max_fd);
    let has_e = populate(exceptfds, &mut eset, &mut max_fd);

    let mut tv = libc::timeval {
        tv_sec: 0,
        tv_usec: 0,
    };
    let tv_ptr = if timeout.is_null() {
        ptr::null_mut()
    } else {
        let wt = unsafe { &*timeout };
        tv.tv_sec = wt.tv_sec as libc::time_t;
        tv.tv_usec = wt.tv_usec as libc::suseconds_t;
        &mut tv
    };

    let res = unsafe {
        libc::select(
            max_fd + 1,
            if has_r { &mut rset } else { ptr::null_mut() },
            if has_w { &mut wset } else { ptr::null_mut() },
            if has_e { &mut eset } else { ptr::null_mut() },
            tv_ptr,
        )
    };
    if res < 0 {
        capture_posix_wsa_error();
        return SOCKET_ERROR;
    }

    let writeback = |dst: *mut WinFdSet, src: &libc::fd_set| {
        if dst.is_null() {
            return;
        }
        let count = unsafe { (*dst).fd_count }.min(64) as usize;
        let mut out_idx = 0usize;
        for i in 0..count {
            let sock = unsafe { (*dst).fd_array[i] };
            let fd = sock as c_int;
            if (0..libc::FD_SETSIZE as c_int).contains(&fd) && unsafe { libc::FD_ISSET(fd, src) } {
                unsafe { (*dst).fd_array[out_idx] = sock };
                out_idx += 1;
            }
        }
        unsafe { (*dst).fd_count = out_idx as u32 };
    };
    writeback(readfds, &rset);
    writeback(writefds, &wset);
    writeback(exceptfds, &eset);
    res
}

unsafe extern "win64" fn wsa_fd_is_set(fd: usize, set: *const WinFdSet) -> i32 {
    if set.is_null() {
        return 0;
    }
    let count = unsafe { (*set).fd_count }.min(64) as usize;
    for i in 0..count {
        if unsafe { (*set).fd_array[i] } == fd {
            return 1;
        }
    }
    0
}

unsafe extern "win64" fn wsa_poll(fds: *mut WinPollFd, nfds: u32, timeout: i32) -> i32 {
    if fds.is_null() || nfds == 0 {
        return 0;
    }
    let count = nfds as usize;
    let mut pfds = Vec::with_capacity(count);
    for i in 0..count {
        let wp = unsafe { &*fds.add(i) };
        pfds.push(libc::pollfd {
            fd: wp.fd as c_int,
            events: wp.events,
            revents: 0,
        });
    }
    let r = unsafe { libc::poll(pfds.as_mut_ptr(), nfds as libc::nfds_t, timeout) };
    if r < 0 {
        capture_posix_wsa_error();
        return SOCKET_ERROR;
    }
    for (i, p) in pfds.iter().enumerate() {
        unsafe { (*fds.add(i)).revents = p.revents };
    }
    r
}

unsafe extern "win64" fn ws_htons(v: u16) -> u16 {
    v.to_be()
}

unsafe extern "win64" fn ws_ntohs(v: u16) -> u16 {
    u16::from_be(v)
}

unsafe extern "win64" fn ws_htonl(v: u32) -> u32 {
    v.to_be()
}

unsafe extern "win64" fn ws_ntohl(v: u32) -> u32 {
    u32::from_be(v)
}

unsafe extern "C" {
    fn inet_addr(cp: *const c_char) -> u32;
    fn inet_pton(af: libc::c_int, src: *const c_char, dst: *mut c_void) -> libc::c_int;
    fn inet_ntop(
        af: libc::c_int,
        src: *const c_void,
        dst: *mut c_char,
        size: libc::socklen_t,
    ) -> *const c_char;
}

unsafe extern "win64" fn ws_inet_addr(cp: *const c_char) -> u32 {
    if cp.is_null() {
        return u32::MAX;
    }
    unsafe { inet_addr(cp) }
}

unsafe extern "win64" fn ws_inet_ntoa(in_addr: u32) -> *const c_char {
    let bytes = in_addr.to_ne_bytes();
    let s = format!("{}.{}.{}.{}\0", bytes[0], bytes[1], bytes[2], bytes[3]);
    INET_NTOA_BUF.with(|cell| {
        let mut buf = [0u8; 32];
        let n = s.len().min(31);
        buf[..n].copy_from_slice(&s.as_bytes()[..n]);
        cell.set(buf);
        cell.as_ptr().cast()
    })
}

unsafe extern "win64" fn ws_inet_pton(af: i32, src: *const c_char, dst: *mut c_void) -> i32 {
    let linux_af = if af == 23 { libc::AF_INET6 } else { af };
    unsafe { inet_pton(linux_af, src, dst) }
}

unsafe extern "win64" fn ws_inet_ntop(
    af: i32,
    src: *const c_void,
    dst: *mut c_char,
    size: usize,
) -> *const c_char {
    let linux_af = if af == 23 { libc::AF_INET6 } else { af };
    unsafe { inet_ntop(linux_af, src, dst, size as libc::socklen_t) }
}

unsafe extern "win64" fn ws_gethostname(name: *mut c_char, namelen: i32) -> i32 {
    if name.is_null() || namelen <= 0 {
        set_wsa_error(WSAEFAULT);
        return SOCKET_ERROR;
    }
    if unsafe { libc::gethostname(name, namelen as usize) } < 0 {
        capture_posix_wsa_error();
        SOCKET_ERROR
    } else {
        0
    }
}

unsafe extern "win64" fn ws_gethostbyname(_name: *const c_char) -> *mut c_void {
    set_wsa_error(WSAHOST_NOT_FOUND);
    ptr::null_mut()
}

unsafe extern "win64" fn ws_gethostbyaddr(
    _addr: *const c_char,
    _len: i32,
    _kind: i32,
) -> *mut c_void {
    set_wsa_error(WSAHOST_NOT_FOUND);
    ptr::null_mut()
}

unsafe extern "win64" fn ws_getaddrinfo(
    node: *const c_char,
    service: *const c_char,
    _hints: *const WinAddrInfo,
    res: *mut *mut WinAddrInfo,
) -> i32 {
    if res.is_null() {
        return WSAEFAULT;
    }
    unsafe { *res = ptr::null_mut() };
    let host = if node.is_null() {
        "127.0.0.1"
    } else {
        unsafe { CStr::from_ptr(node) }.to_str().unwrap_or("")
    };
    if host != "localhost" && host != "127.0.0.1" && host != "::1" && !host.is_empty() {
        set_wsa_error(WSAHOST_NOT_FOUND);
        return WSAHOST_NOT_FOUND;
    }
    let port: u16 = if service.is_null() {
        0
    } else {
        unsafe { CStr::from_ptr(service) }
            .to_str()
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(0)
    };
    let sin = Box::new(libc::sockaddr_in {
        sin_family: libc::AF_INET as u16,
        sin_port: port.to_be(),
        sin_addr: libc::in_addr {
            s_addr: u32::from_be_bytes([127, 0, 0, 1]).to_be(),
        },
        sin_zero: [0; 8],
    });
    let ai = Box::new(WinAddrInfo {
        ai_flags: 0,
        ai_family: libc::AF_INET,
        ai_socktype: libc::SOCK_STREAM,
        ai_protocol: libc::IPPROTO_TCP,
        ai_addrlen: std::mem::size_of::<libc::sockaddr_in>(),
        ai_canonname: ptr::null_mut(),
        ai_addr: Box::into_raw(sin).cast(),
        ai_next: ptr::null_mut(),
    });
    unsafe { *res = Box::into_raw(ai) };
    0
}

unsafe extern "win64" fn ws_freeaddrinfo(mut ai: *mut WinAddrInfo) {
    while !ai.is_null() {
        let cur = unsafe { Box::from_raw(ai) };
        if !cur.ai_addr.is_null() {
            drop(unsafe { Box::from_raw(cur.ai_addr as *mut libc::sockaddr_in) });
        }
        ai = cur.ai_next;
    }
}

unsafe extern "win64" fn ws_fail_host_not_found() -> i32 {
    set_wsa_error(WSAHOST_NOT_FOUND);
    WSAHOST_NOT_FOUND
}

unsafe extern "win64" fn ws_fail_socket_error() -> i32 {
    set_wsa_error(WSAEHOSTUNREACH);
    SOCKET_ERROR
}

unsafe extern "win64" fn ws_fail_null() -> *mut c_void {
    set_wsa_error(WSAHOST_NOT_FOUND);
    ptr::null_mut()
}

pub(super) fn resolve_ws2(symbol: &larp_pe::ImportSymbol) -> Option<usize> {
    match symbol {
        larp_pe::ImportSymbol::Ordinal(ord) => match ord {
            1 => Some(ws_accept as *const () as usize),
            2 => Some(ws_bind as *const () as usize),
            3 => Some(ws_closesocket as *const () as usize),
            4 => Some(ws_connect as *const () as usize),
            5 => Some(ws_getpeername as *const () as usize),
            6 => Some(ws_getsockname as *const () as usize),
            7 => Some(ws_getsockopt as *const () as usize),
            8 => Some(ws_htonl as *const () as usize),
            9 => Some(ws_htons as *const () as usize),
            10 => Some(ws_inet_addr as *const () as usize),
            11 => Some(ws_inet_ntoa as *const () as usize),
            12 => Some(ws_ioctlsocket as *const () as usize),
            13 => Some(ws_listen as *const () as usize),
            14 => Some(ws_ntohl as *const () as usize),
            15 => Some(ws_ntohs as *const () as usize),
            16 => Some(ws_recv as *const () as usize),
            17 => Some(ws_recvfrom as *const () as usize),
            18 => Some(ws_select as *const () as usize),
            19 => Some(ws_send as *const () as usize),
            20 => Some(ws_sendto as *const () as usize),
            21 => Some(ws_setsockopt as *const () as usize),
            22 => Some(ws_shutdown as *const () as usize),
            23 => Some(ws_socket as *const () as usize),
            52 => Some(ws_gethostbyname as *const () as usize),
            57 => Some(ws_gethostname as *const () as usize),
            111 => Some(wsa_get_last_error as *const () as usize),
            112 => Some(wsa_set_last_error as *const () as usize),
            115 => Some(wsa_startup as *const () as usize),
            116 => Some(wsa_cleanup as *const () as usize),
            151 => Some(wsa_fd_is_set as *const () as usize),
            _ => None,
        },
        larp_pe::ImportSymbol::Name { name, .. } => match name.as_str() {
            "accept" => Some(ws_accept as *const () as usize),
            "bind" => Some(ws_bind as *const () as usize),
            "closesocket" => Some(ws_closesocket as *const () as usize),
            "connect" => Some(ws_connect as *const () as usize),
            "getpeername" => Some(ws_getpeername as *const () as usize),
            "getsockname" => Some(ws_getsockname as *const () as usize),
            "getsockopt" => Some(ws_getsockopt as *const () as usize),
            "htonl" => Some(ws_htonl as *const () as usize),
            "htons" => Some(ws_htons as *const () as usize),
            "inet_addr" => Some(ws_inet_addr as *const () as usize),
            "inet_ntoa" => Some(ws_inet_ntoa as *const () as usize),
            "inet_pton" => Some(ws_inet_pton as *const () as usize),
            "inet_ntop" => Some(ws_inet_ntop as *const () as usize),
            "ioctlsocket" => Some(ws_ioctlsocket as *const () as usize),
            "listen" => Some(ws_listen as *const () as usize),
            "ntohl" => Some(ws_ntohl as *const () as usize),
            "ntohs" => Some(ws_ntohs as *const () as usize),
            "recv" => Some(ws_recv as *const () as usize),
            "recvfrom" => Some(ws_recvfrom as *const () as usize),
            "select" => Some(ws_select as *const () as usize),
            "send" => Some(ws_send as *const () as usize),
            "sendto" => Some(ws_sendto as *const () as usize),
            "setsockopt" => Some(ws_setsockopt as *const () as usize),
            "shutdown" => Some(ws_shutdown as *const () as usize),
            "socket" => Some(ws_socket as *const () as usize),
            "gethostbyname" => Some(ws_gethostbyname as *const () as usize),
            "gethostbyaddr" => Some(ws_gethostbyaddr as *const () as usize),
            "gethostname" => Some(ws_gethostname as *const () as usize),
            "getaddrinfo" => Some(ws_getaddrinfo as *const () as usize),
            "freeaddrinfo" | "FreeAddrInfoW" => Some(ws_freeaddrinfo as *const () as usize),
            "WSAGetLastError" => Some(wsa_get_last_error as *const () as usize),
            "WSASetLastError" => Some(wsa_set_last_error as *const () as usize),
            "WSAStartup" => Some(wsa_startup as *const () as usize),
            "WSACleanup" => Some(wsa_cleanup as *const () as usize),
            "__WSAFDIsSet" => Some(wsa_fd_is_set as *const () as usize),
            "WSAPoll" => Some(wsa_poll as *const () as usize),
            "GetAddrInfoExA" | "GetAddrInfoExW" | "GetAddrInfoW" | "GetNameInfoW"
            | "getnameinfo" => Some(ws_fail_host_not_found as *const () as usize),
            "WSAAsyncGetHostByAddr" | "WSAAsyncGetHostByName" => {
                Some(ws_fail_null as *const () as usize)
            }
            "WSAConnect" | "WSAConnectByList" | "WSAConnectByNameA" | "WSAConnectByNameW"
            | "WSAIoctl" | "WSAJoinLeaf" | "WSASendMsg" | "WSASendTo" => {
                Some(ws_fail_socket_error as *const () as usize)
            }
            _ => None,
        },
    }
}
