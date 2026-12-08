use super::{normalize_ssh_tab_host, tmux_tab_title_parts};

#[test]
fn displays_only_the_ssh_alias_or_address() {
    for (target, display) in [
        ("build-box", "build-box"),
        ("alice@server.example.org", "server.example.org"),
        ("root@192.0.2.1", "192.0.2.1"),
        ("root@[2001:db8::1]", "2001:db8::1"),
    ] {
        assert_eq!(normalize_ssh_tab_host(target), Some(display));
    }
    assert_eq!(normalize_ssh_tab_host("alice@"), None);
    assert_eq!(normalize_ssh_tab_host("foo\x1b[31m"), None);
}

#[test]
fn displays_foreground_program_without_replacing_the_ssh_host() {
    assert_eq!(
        tmux_tab_title_parts("warpl:tmux:codex"),
        (None, Some("codex"))
    );
    assert_eq!(tmux_tab_title_parts("warpl:tmux:zsh"), (None, None));
    assert_eq!(
        tmux_tab_title_parts("warpl:ssh:build-box|warpl:app:codex"),
        (Some("build-box"), Some("codex"))
    );
    assert_eq!(
        tmux_tab_title_parts("warpl:ssh:build-box|warpl:app:bash"),
        (Some("build-box"), None)
    );
    assert_eq!(
        tmux_tab_title_parts("warpl:ssh:build-box|unstructured terminal title"),
        (Some("build-box"), None)
    );
}
