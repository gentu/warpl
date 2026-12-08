use super::*;

#[test]
fn new_panes_start_with_automatic_suggestions_unpaused() {
    assert!(!PtySuggestions::default().paused);
}

#[test]
fn recognizes_common_shell_prompts_without_sending_host_or_directory() {
    let shell_prompt_command =
        |line: &'static str| shell_prompt_parts(line).map(|(_, command)| command);
    assert_eq!(
        shell_prompt_command("user@host ~ % echo Hleo"),
        Some("echo Hleo")
    );
    assert_eq!(
        shell_prompt_command("user@host:/tmp$ git sta"),
        Some("git sta")
    );
    assert_eq!(shell_prompt_command("root@host:/tmp# "), Some(""));
    assert_eq!(shell_prompt_command("echo 'the price is $ 50'"), None);
    assert_eq!(shell_prompt_command("let email = \"user@host\";"), None);
}

#[test]
fn requires_the_typed_text_to_appear_on_the_same_row() {
    let before = VisibleLine {
        cursor: Point::new(3, 4),
        text: "hell".into(),
        suffix: String::new(),
    };
    for (row, column, text, accepted) in [
        (3, 5, "hello", true),
        (3, 5, "hell*", false),
        (3, 5, "hell•", false),
        (3, 5, "hell", false),
        (3, 4, "help", false),
        (4, 5, "hello", false),
        (3, 6, "helloo", false),
    ] {
        let after = VisibleLine {
            cursor: Point::new(row, column),
            text: text.into(),
            suffix: String::new(),
        };
        assert_eq!(
            after.matches_edit(&before, &VisibleEdit::Insert("o".into())),
            accepted,
            "{text}"
        );
    }
}

#[test]
fn cursor_motion_over_existing_text_does_not_count_as_an_edit() {
    let before = VisibleLine {
        cursor: Point::new(0, 4),
        text: "hell".into(),
        suffix: "o".into(),
    };
    let after = VisibleLine {
        cursor: Point::new(0, 5),
        text: "hello".into(),
        suffix: String::new(),
    };
    assert!(!after.matches_edit(&before, &VisibleEdit::Insert("o".into())));
}

#[test]
fn unicode_commit_uses_display_columns() {
    let before = VisibleLine {
        cursor: Point::new(2, 4),
        text: "git ".into(),
        suffix: String::new(),
    };
    for (text, width) in [("ч", 1), ("日本", 4), ("ž", 1)] {
        let after = VisibleLine {
            cursor: Point::new(2, 4 + width),
            text: format!("git {text}"),
            suffix: String::new(),
        };
        assert!(after.matches_edit(&before, &VisibleEdit::Insert(text.into())));
    }
    for text in ["a\x1b", ""] {
        assert!(
            VisibleEdit::from_input(PtyInputSource::TypedCharacters, text.as_bytes()).is_none()
        );
    }
    assert!(VisibleEdit::from_input(PtyInputSource::TypedCharacters, &[b'a'; 65]).is_none());
}

#[test]
fn predicts_after_insert_replace_or_delete_in_the_middle_of_a_line() {
    let line = |col, text: &str, suffix: &str| VisibleLine {
        cursor: Point::new(0, col),
        text: text.into(),
        suffix: suffix.into(),
    };
    let before = line(2, "he", "ol world");
    assert!(line(3, "hel", "ol world").matches_edit(&before, &VisibleEdit::Insert("l".into())));
    assert!(line(3, "hel", "l world").matches_edit(&before, &VisibleEdit::Insert("l".into())));
    assert!(line(1, "h", "ol world").matches_edit(&before, &VisibleEdit::Backspace));
    assert!(line(2, "he", "l world").matches_edit(&before, &VisibleEdit::Delete));

    assert!(!line(1, "h", "eol world").matches_edit(&before, &VisibleEdit::Backspace));
    assert!(!line(2, "he", "world").matches_edit(&before, &VisibleEdit::Delete));
    assert!(matches!(
        VisibleEdit::from_input(PtyInputSource::Keyboard, b"\x7f"),
        Some(VisibleEdit::Backspace)
    ));
    assert!(matches!(
        VisibleEdit::from_input(PtyInputSource::Keyboard, b"\x1b[3~"),
        Some(VisibleEdit::Delete)
    ));
    assert!(VisibleEdit::from_input(PtyInputSource::Other, b"paste").is_none());
}

#[test]
fn submitted_command_history_is_scoped_to_the_host_and_respects_the_limit() {
    let scope = |host: &str| PtyHistoryScope {
        session: None,
        ssh_host: Some(host.to_owned()),
        prompt_identity: "server".to_owned(),
    };
    let mut suggestions = PtySuggestions::default();
    suggestions.remember(scope("first"), "git status --short");
    suggestions.remember(scope("second"), "git status --branch");
    suggestions.remember(scope("first"), "git diff --stat");
    suggestions.remember(scope("first"), "git status --token sensitive");
    assert_eq!(suggestions.history.len(), 3);
    assert_eq!(
        suggestions.history_for(&scope("first"), "git sta", 1),
        ["git diff --stat"]
    );
    assert!(
        suggestions
            .history_for(&scope("first"), "git sta", 0)
            .is_empty()
    );
}
