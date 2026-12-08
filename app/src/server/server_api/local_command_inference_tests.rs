use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpListener;
use std::thread;

use super::*;

#[test]
fn accepts_only_loopback_origins() {
    for url in ["http://127.0.0.1:11434", "http://[::1]:11434"] {
        assert_eq!(generation_endpoint(url).unwrap().path(), "/api/generate");
    }
    for url in [
        "http://localhost",
        "https://app.warp.dev",
        "http://192.168.1.1",
        "http://127.0.0.1/path",
        "http://127.0.0.1?query",
        "http://127.0.0.1#fragment",
        "http://secret@127.0.0.1",
        "file:///tmp",
    ] {
        assert!(generation_endpoint(url).is_none(), "{url}");
    }
}

#[test]
fn preserves_shell_quoting_and_unicode() {
    let response =
        json!({"response": json!({"command": "printf '%s' 'ž'"}).to_string(), "done": true});
    assert_eq!(
        parse_generated_command(&serde_json::to_vec(&response).unwrap()).as_deref(),
        Some("printf '%s' 'ž'")
    );
}

#[test]
fn rejects_incomplete_or_unsafe_text() {
    assert!(parse_generated_command(b"invalid json").is_none());
    assert!(parse_generated_command(br#"{"response":"ls","done":true}"#).is_none());
    assert!(
        parse_generated_command(br#"{"response":"{\"command\":\"ls\"}","done":false}"#).is_none()
    );
    assert!(
        parse_generated_command(
            br#"{"response":"{\"command\":\"ls\"}","done":true,"done_reason":"length"}"#
        )
        .is_none()
    );
    for command in [
        "",
        "ls\nwhoami",
        "ls\u{1b}",
        "```ls```",
        "echo {{arg}}",
        "ls\u{202e}",
    ] {
        let response = json!({"response": json!({"command": command}).to_string(), "done": true});
        assert!(parse_generated_command(&serde_json::to_vec(&response).unwrap()).is_none());
    }
}

fn mock_server(reply: impl Into<String>) -> (String, thread::JoinHandle<serde_json::Value>) {
    let reply = reply.into();
    let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
    let origin = format!("http://{}", listener.local_addr().unwrap());
    listener.set_nonblocking(true).unwrap();
    let worker = thread::spawn(move || {
        let deadline = std::time::Instant::now() + Duration::from_secs(5);
        let mut socket = loop {
            match listener.accept() {
                Ok((socket, _)) => break socket,
                Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {
                    assert!(std::time::Instant::now() < deadline, "no mock request");
                    thread::sleep(Duration::from_millis(5));
                }
                Err(error) => panic!("{error}"),
            }
        };
        socket.set_nonblocking(false).unwrap();
        socket
            .set_read_timeout(Some(Duration::from_secs(5)))
            .unwrap();
        let mut reader = BufReader::new(&mut socket);
        let mut line = String::new();
        reader.read_line(&mut line).unwrap();
        assert_eq!(line, "POST /api/generate HTTP/1.1\r\n");
        let mut content_length = None;
        loop {
            line.clear();
            assert_ne!(reader.read_line(&mut line).unwrap(), 0);
            if line == "\r\n" {
                break;
            }
            if let Some(value) = line.to_ascii_lowercase().strip_prefix("content-length:") {
                content_length = Some(value.trim().parse::<usize>().unwrap());
            }
            assert!(!line.to_ascii_lowercase().starts_with("authorization:"));
        }
        let mut body = vec![0; content_length.unwrap()];
        reader.read_exact(&mut body).unwrap();
        socket.write_all(reply.as_bytes()).unwrap();
        serde_json::from_slice(&body).unwrap()
    });
    (origin, worker)
}

#[tokio::test]
async fn selection_suggestion_preserves_multiline_code_and_refuses_secrets() {
    let (origin, worker) = mock_server(concat!(
        "HTTP/1.1 200 OK\r\nConnection: close\r\n\r\n",
        r#"{"response":"{\"text\":\"if ready:\\n    print('ž')\"}","done":true}"#
    ));
    let provider = LocalCommandInference::new(&origin, "test-model".into()).unwrap();
    let secret = format!("ghp_{}", "x".repeat(36));
    assert!(matches!(
        provider.suggest_edit(&secret).await,
        Err(GenerationError::BadPrompt)
    ));
    let selection = "if ready:\n    pritn('ž')";
    assert_eq!(
        provider.suggest_edit(selection).await.unwrap(),
        "if ready:\n    print('ž')"
    );
    let body = worker.join().unwrap();
    let prompt: serde_json::Value = serde_json::from_str(body["prompt"].as_str().unwrap()).unwrap();
    assert_eq!(prompt["selection"], selection);
}

#[tokio::test]
async fn prediction_uses_safe_history_without_limiting_alternatives() {
    let (origin, worker) = mock_server(concat!(
        "HTTP/1.1 200 OK\r\nConnection: close\r\n\r\n",
        r#"{"response":"{\"commands\":[\"git status --branch\"]}","done":true}"#
    ));
    let provider = LocalCommandInference::new(&origin, "test-model".into()).unwrap();
    let history = vec![
        "git status --short".into(),
        "git status --short".into(),
        "git diff --stat".into(),
        "git status --token bogus".into(),
        "curl example.org".into(),
    ];
    assert_eq!(
        provider
            .predict_with_history("git sta", 3, history)
            .await
            .unwrap(),
        ["git status --branch"]
    );
    let body = worker.join().unwrap();
    let prompt: serde_json::Value = serde_json::from_str(body["prompt"].as_str().unwrap()).unwrap();
    assert_eq!(
        prompt,
        json!({
            "partial_command": "git sta",
            "recent_command_history": ["git status --short", "git diff --stat"],
        })
    );
}

#[tokio::test]
async fn terminal_edit_returns_distinct_single_line_alternatives() {
    let response = json!({
        "response": json!({
            "commands": ["pritn('ž')", "print('ž')", "print('ž')", "bad\nline", "print(\"ž\")"]
        }).to_string(),
        "done": true
    });
    let (origin, worker) = mock_server(format!(
        "HTTP/1.1 200 OK\r\nConnection: close\r\n\r\n{response}"
    ));
    let provider = LocalCommandInference::new(&origin, "test-model".into()).unwrap();
    assert_eq!(
        provider.suggest_pty_edits("pritn('ž')", 2).await.unwrap(),
        ["print('ž')", "print(\"ž\")"]
    );
    let body = worker.join().unwrap();
    assert_eq!(body["format"]["properties"]["commands"]["maxItems"], 2);
}

#[tokio::test]
async fn translates_through_native_ollama_api() {
    let (origin, worker) = mock_server(concat!(
        "HTTP/1.1 200 OK\r\nConnection: close\r\n\r\n",
        r#"{"response":"{\"command\":\"ls -a\"}","done":true}"#
    ));
    let provider = LocalCommandInference::new(&origin, "test-model".into()).unwrap();
    assert!(provider.generate("list hidden files").await.is_ok());
    let body = worker.join().unwrap();
    assert_eq!(body["model"], "test-model");
    assert_eq!(body["prompt"], "list hidden files");
    assert_eq!(body["stream"], false);
    assert_eq!(body["think"], false);
    assert_eq!(body["format"]["properties"]["command"]["type"], "string");
}

#[tokio::test]
async fn rejects_redirects() {
    let (origin, worker) = mock_server(
        "HTTP/1.1 307 Temporary Redirect\r\nLocation: https://example.invalid/\r\nContent-Length: 0\r\n\r\n",
    );
    let provider = LocalCommandInference::new(&origin, "test-model".into()).unwrap();
    assert!(matches!(
        provider.generate("list files").await,
        Err(GenerationError::AiProviderError)
    ));
    worker.join().unwrap();
}

#[tokio::test]
async fn rejects_oversized_response() {
    let body = "x".repeat(MAX_RESPONSE_BYTES + 1);
    let reply = format!(
        "HTTP/1.1 200 OK\r\nConnection: close\r\nContent-Length: {}\r\n\r\n{body}",
        body.len()
    );
    let (origin, worker) = mock_server(reply);
    let provider = LocalCommandInference::new(&origin, "test-model".into()).unwrap();
    assert!(matches!(
        provider.generate("list files").await,
        Err(GenerationError::AiProviderError)
    ));
    worker.join().unwrap();
}

#[tokio::test]
async fn predicts_completions_and_corrections_with_a_configurable_limit() {
    let (origin, worker) = mock_server(concat!(
        "HTTP/1.1 200 OK\r\nConnection: close\r\n\r\n",
        r#"{"response":"{\"commands\":[\"gti sta\",\"git status\",\"git status\",\"git status; ls\",\"git status --short\",\"git stash list\",\"git stage\"]}","done":true}"#
    ));
    let provider = LocalCommandInference::new(&origin, "test-model".into()).unwrap();
    let commands = provider
        .predict_with_history("gti sta", 3, Vec::new())
        .await
        .unwrap();
    assert_eq!(
        commands,
        ["git status", "git status --short", "git stash list"]
    );
    let body = worker.join().unwrap();
    assert_eq!(body["prompt"], r#"Partial command: "gti sta""#);
    assert_eq!(body["format"]["properties"]["commands"]["maxItems"], 3);
}

#[tokio::test]
async fn filters_quote_only_rewrites_and_equivalent_variants() {
    let (origin, worker) = mock_server(concat!(
        "HTTP/1.1 200 OK\r\nConnection: close\r\n\r\n",
        r#"{"response":"{\"commands\":[\"printf \\\"Heol l wrod\\\"\",\"printf 'Hello world'\",\"printf \\\"Hello world\\\"\",\"printf 'Hello, world!'\",\"printf 'Hello, world.'\"]}","done":true}"#
    ));
    let provider = LocalCommandInference::new(&origin, "test-model".into()).unwrap();
    let commands = provider
        .predict_commands("printf 'Heol l wrod'", 3, Vec::new())
        .await
        .unwrap();
    assert_eq!(
        commands,
        [
            "printf 'Hello world'",
            "printf 'Hello, world!'",
            "printf 'Hello, world.'"
        ]
    );
    worker.join().unwrap();
}

#[tokio::test]
async fn corrects_a_quoted_message_and_preserves_its_shell_wrapper() {
    let (origin, worker) = mock_server(concat!(
        "HTTP/1.1 200 OK\r\nConnection: close\r\n\r\n",
        r#"{"response":"{\"commands\":[\"Heol l wrod\",\"Hello world\",\"Hello, world!\",\"Hello, world's friend.\"]}","done":true}"#
    ));
    let provider = LocalCommandInference::new(&origin, "test-model".into()).unwrap();
    let commands = provider
        .predict_commands("echo 'Heol l wrod '", 3, Vec::new())
        .await
        .unwrap();
    assert_eq!(
        commands,
        [
            "echo 'Hello world '",
            "echo 'Hello, world! '",
            "echo 'Hello, world'\\''s friend. '"
        ]
    );
    assert_eq!(worker.join().unwrap()["prompt"], "Heol l wrod");
}

#[tokio::test]
async fn corrects_plain_echo_without_adding_quotes_or_shell_syntax() {
    let (origin, worker) = mock_server(concat!(
        "HTTP/1.1 200 OK\r\nConnection: close\r\n\r\n",
        r#"{"response":"{\"commands\":[\"Heol l Wrod\",\"Hello world!\",\"Hello world\",\"Hello, world.\"]}","done":true}"#
    ));
    let provider = LocalCommandInference::new(&origin, "test-model".into()).unwrap();
    let commands = provider
        .predict_commands("echo Heol l Wrod", 3, Vec::new())
        .await
        .unwrap();
    assert_eq!(commands, ["echo Hello world", "echo Hello, world."]);
    assert_eq!(worker.join().unwrap()["prompt"], "Heol l Wrod");
    assert!(equivalent_prediction(
        "echo Heol l Wrod",
        "echo \"Heol l Wrod\""
    ));
}

#[test]
fn rejects_likely_secrets_and_non_command_prefixes() {
    assert!(completion_input_is_allowed("printf 'Hello, wor"));
    for prefix in [
        "API_KEY=sample",
        "curl --header 'Authorization: Bearer sample",
        "cat ~/.ssh/id_ed25519",
        "echo ghp_abc",
        "echo sample\nls",
        "# list hidden files",
    ] {
        assert!(!completion_input_is_allowed(prefix));
    }
}

#[tokio::test]
async fn changing_provider_settings_uses_the_new_origin_and_model() {
    let reply = concat!(
        "HTTP/1.1 200 OK\r\nConnection: close\r\n\r\n",
        r#"{"response":"{\"command\":\"ls -a\"}","done":true}"#
    );
    let (first_origin, first_worker) = mock_server(reply);
    let (second_origin, second_worker) = mock_server(reply);
    let first = LocalCommandInference::new(&first_origin, "first-model".into()).unwrap();
    let second = LocalCommandInference::new(&second_origin, "second-model".into()).unwrap();

    assert!(first.generate("list hidden files").await.is_ok());
    assert!(second.generate("list hidden files").await.is_ok());
    assert_eq!(first_worker.join().unwrap()["model"], "first-model");
    assert_eq!(second_worker.join().unwrap()["model"], "second-model");
}
