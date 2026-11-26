use super::*;

#[test]
fn recovers_command_and_control_shortcuts_on_non_ascii_layouts() {
    for modifiers in [
        ModifiersState {
            cmd: true,
            ..Default::default()
        },
        ModifiersState {
            ctrl: true,
            ..Default::default()
        },
    ] {
        assert_eq!(shortcut_key("к", modifiers, || Some('r')), "r");
        assert_eq!(shortcut_key("к", modifiers, || None), "к");
    }
}

#[test]
fn preserves_typing_and_existing_ascii_shortcuts() {
    let alt = ModifiersState {
        alt: true,
        ..Default::default()
    };
    let cmd = ModifiersState {
        cmd: true,
        ..Default::default()
    };
    assert_eq!(
        shortcut_key("к", ModifiersState::default(), || panic!()),
        "к"
    );
    assert_eq!(shortcut_key("é", alt, || panic!()), "é");
    assert_eq!(shortcut_key("z", cmd, || panic!()), "z");
    assert_eq!(shortcut_key("left", cmd, || panic!()), "left");
}
