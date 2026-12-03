//! A direct user message sent mid-turn must reach the model at the earliest
//! safe boundary, ahead of automatic follow-ups, without cancelling real work.

use super::*;
use jcode_agent_runtime::SoftInterruptMessage;
use serde_json::{Value, json};
use std::sync::Mutex;

type Requests = Arc<Mutex<Vec<Vec<Message>>>>;

/// First request: a slow real tool, then a long `bg wait`. Later requests
/// answer in text. Every request's history is recorded.
#[derive(Clone)]
struct ScriptProvider {
    requests: Requests,
    first_round: Vec<(&'static str, &'static str, Value)>,
}

#[async_trait]
impl Provider for ScriptProvider {
    async fn complete(
        &self,
        messages: &[Message],
        _: &[ToolDefinition],
        _: &str,
        _: Option<&str>,
    ) -> Result<EventStream> {
        let call = {
            let mut requests = self.requests.lock().unwrap();
            requests.push(messages.to_vec());
            requests.len()
        };
        let events = if call == 1 {
            let mut events = Vec::new();
            for (id, name, input) in self.first_round.clone() {
                events.push(StreamEvent::ToolUseStart {
                    id: id.into(),
                    name: name.into(),
                });
                events.push(StreamEvent::ToolInputDeltaFor {
                    id: id.into(),
                    delta: input.to_string(),
                });
                events.push(StreamEvent::ToolUseEndFor { id: id.into() });
            }
            events.push(StreamEvent::MessageEnd {
                stop_reason: Some("tool_use".into()),
            });
            events
        } else {
            vec![
                StreamEvent::TextDelta("answered".into()),
                StreamEvent::MessageEnd {
                    stop_reason: Some("end_turn".into()),
                },
            ]
        };
        Ok(Box::pin(futures::stream::iter(events.into_iter().map(Ok))))
    }
    fn name(&self) -> &str {
        "user-question-priority"
    }
    fn supports_compaction(&self) -> bool {
        false
    }
    fn fork(&self) -> Arc<dyn Provider> {
        Arc::new(self.clone())
    }
}

/// Real in-flight work: must finish with its own output.
struct SlowTool;
#[async_trait]
impl crate::tool::Tool for SlowTool {
    fn name(&self) -> &str {
        "slow"
    }
    fn description(&self) -> &str {
        "slow work"
    }
    fn parameters_schema(&self) -> Value {
        json!({"type":"object"})
    }
    async fn execute(&self, _: Value, _: crate::tool::ToolContext) -> Result<ToolOutput> {
        tokio::time::sleep(Duration::from_millis(400)).await;
        Ok(ToolOutput::new("slow work finished"))
    }
}

/// A `bg wait` whose dependency takes an hour.
struct LongWait;
#[async_trait]
impl crate::tool::Tool for LongWait {
    fn name(&self) -> &str {
        "bg"
    }
    fn description(&self) -> &str {
        "wait"
    }
    fn parameters_schema(&self) -> Value {
        json!({"type":"object"})
    }
    async fn execute(&self, _: Value, _: crate::tool::ToolContext) -> Result<ToolOutput> {
        tokio::time::sleep(Duration::from_secs(3600)).await;
        Ok(ToolOutput::new("worker finished"))
    }
}

fn text_of(message: &Message) -> String {
    message
        .content
        .iter()
        .filter_map(|block| match block {
            ContentBlock::Text { text, .. } => Some(text.as_str()),
            ContentBlock::ToolResult { content, .. } => Some(content.as_str()),
            _ => None,
        })
        .collect::<Vec<_>>()
        .join("\n")
}

fn tool_result(messages: &[Message], id: &str) -> Option<String> {
    messages
        .iter()
        .flat_map(|m| m.content.iter())
        .find_map(|block| match block {
            ContentBlock::ToolResult {
                tool_use_id,
                content,
                ..
            } if tool_use_id == id => Some(content.clone()),
            _ => None,
        })
}

fn push(
    queue: &jcode_agent_runtime::SoftInterruptQueue,
    content: &str,
    source: SoftInterruptSource,
) {
    queue.lock().unwrap().push(SoftInterruptMessage {
        content: content.into(),
        images: Vec::new(),
        urgent: false,
        source,
        client_id: None,
    });
}

#[tokio::test]
async fn user_question_preempts_long_wait_and_is_answered_before_worker_notices() {
    let _sandbox = crate::auth::test_sandbox::AuthTestSandbox::new().unwrap();
    let requests: Requests = Arc::new(Mutex::new(Vec::new()));
    let provider = Arc::new(ScriptProvider {
        requests: requests.clone(),
        first_round: vec![
            ("slow-1", "slow", json!({})),
            (
                "wait-1",
                "bg",
                json!({"action": "wait", "task_id": "worker"}),
            ),
        ],
    });
    let registry = Registry::empty();
    registry.register("slow".into(), Arc::new(SlowTool)).await;
    registry.register("bg".into(), Arc::new(LongWait)).await;
    let mut agent = Agent::new(provider, registry);
    agent.add_message(
        Role::User,
        vec![ContentBlock::Text {
            text: "fix the bugs".into(),
            cache_control: None,
        }],
    );
    let queue = agent.soft_interrupt_queue();
    let (tx, mut rx) = tokio_mpsc::unbounded_channel();
    let task = tokio::spawn(async move {
        agent.run_turn_streaming_mpsc(tx).await.unwrap();
        agent
    });

    // While the slow tool runs, a worker notice arrives, then the user asks.
    tokio::time::timeout(Duration::from_secs(10), async {
        loop {
            if let Some(ServerEvent::ToolExec { id, .. }) = rx.recv().await
                && id == "slow-1"
            {
                break;
            }
        }
    })
    .await
    .expect("slow tool starts");
    push(
        &queue,
        "worker A finished task 3",
        SoftInterruptSource::BackgroundTask,
    );
    push(
        &queue,
        "what is the status of bug 2?",
        SoftInterruptSource::User,
    );
    push(
        &queue,
        "worker B finished task 4",
        SoftInterruptSource::System,
    );

    let agent = tokio::time::timeout(Duration::from_secs(10), task)
        .await
        .expect("the user's question must not wait for the hour-long bg wait")
        .unwrap();

    let requests = requests.lock().unwrap().clone();
    assert_eq!(
        requests.len(),
        3,
        "answer request, then a follow-up request carrying the notices"
    );
    let second = &requests[1];

    // In-flight real work was not cancelled; every tool call stays paired.
    let slow = tool_result(second, "slow-1").expect("slow call keeps its result");
    assert!(slow.ends_with("slow work finished"), "{slow}");
    let wait_result = tool_result(second, "wait-1").expect("wait call keeps its result");
    assert!(
        wait_result.contains("user sent a new message"),
        "wait result explains the early return: {wait_result}"
    );
    assert!(wait_result.contains("still running"), "{wait_result}");

    // The answering request carries only the question and the answer-first
    // reminder. Provider-bound text may carry a timestamp prefix.
    let texts: Vec<String> = second.iter().map(text_of).collect();
    let tail = &texts[texts.len() - 2..];
    assert!(
        tail[0].ends_with("what is the status of bug 2?"),
        "{tail:?}"
    );
    assert!(tail[1].contains("<system-reminder>"), "{}", tail[1]);
    assert!(tail[1].contains("Answer it first"), "{}", tail[1]);
    assert!(
        !texts
            .iter()
            .any(|text| text.contains("worker A") || text.contains("worker B")),
        "notices must not be delivered before the answer"
    );

    // Notices are durable: delivered, in order, after the answer.
    let third: Vec<String> = requests[2].iter().map(text_of).collect();
    let tail = &third[third.len() - 3..];
    assert!(tail[0].ends_with("answered"), "{tail:?}");
    assert!(tail[1].ends_with("worker A finished task 3"), "{tail:?}");
    assert!(tail[2].ends_with("worker B finished task 4"), "{tail:?}");
    assert_eq!(agent.soft_interrupt_count(), 0);
}

#[tokio::test]
async fn injection_delivers_direct_user_messages_and_keeps_notices_queued() {
    let _sandbox = crate::auth::test_sandbox::AuthTestSandbox::new().unwrap();
    let provider: Arc<dyn Provider> = Arc::new(NativeAutoCompactionProvider);
    let registry = Registry::new(provider.clone()).await;
    let mut agent = Agent::new(provider, registry);
    agent.queue_soft_interrupt(
        "notice".into(),
        vec![],
        false,
        SoftInterruptSource::BackgroundTask,
    );
    agent.queue_soft_interrupt("question?".into(), vec![], false, SoftInterruptSource::User);
    let first = agent.inject_soft_interrupts();
    assert_eq!(first.len(), 1);
    assert_eq!(first[0].content, "question?");
    assert_eq!(agent.soft_interrupt_count(), 1, "notice stays queued");
    let last = agent.session.messages.last().unwrap();
    assert_eq!(
        last.display_role,
        Some(crate::session::StoredDisplayRole::System)
    );

    // Notices alone are delivered normally, with no answer-first reminder.
    let before = agent.session.messages.len();
    let second = agent.inject_soft_interrupts();
    assert_eq!(second.len(), 1);
    assert_eq!(second[0].content, "notice");
    assert_eq!(agent.session.messages.len(), before + 1);
}

/// An urgent user message skips the remaining tools at Point C. Point D must
/// not then drain the retained notices into the same answering request.
#[tokio::test]
async fn urgent_user_message_at_point_c_keeps_notices_for_after_the_answer() {
    let _sandbox = crate::auth::test_sandbox::AuthTestSandbox::new().unwrap();
    let requests: Requests = Arc::new(Mutex::new(Vec::new()));
    let provider = Arc::new(ScriptProvider {
        requests: requests.clone(),
        first_round: vec![("slow-1", "slow", json!({})), ("slow-2", "slow", json!({}))],
    });
    let registry = Registry::empty();
    registry.register("slow".into(), Arc::new(SlowTool)).await;
    let mut agent = Agent::new(provider, registry);
    agent.add_message(
        Role::User,
        vec![ContentBlock::Text {
            text: "fix the bugs".into(),
            cache_control: None,
        }],
    );
    let queue = agent.soft_interrupt_queue();
    let (tx, mut rx) = tokio_mpsc::unbounded_channel();
    let task = tokio::spawn(async move {
        agent.run_turn_streaming_mpsc(tx).await.unwrap();
        agent
    });
    tokio::time::timeout(Duration::from_secs(10), async {
        loop {
            if let Some(ServerEvent::ToolExec { id, .. }) = rx.recv().await
                && id == "slow-1"
            {
                break;
            }
        }
    })
    .await
    .expect("slow tool starts");
    push(
        &queue,
        "worker A finished task 3",
        SoftInterruptSource::BackgroundTask,
    );
    queue.lock().unwrap().push(SoftInterruptMessage {
        content: "stop, what broke?".into(),
        images: Vec::new(),
        urgent: true,
        source: SoftInterruptSource::User,
        client_id: None,
    });

    let agent = tokio::time::timeout(Duration::from_secs(10), task)
        .await
        .expect("turn finishes")
        .unwrap();
    let requests = requests.lock().unwrap().clone();
    assert_eq!(requests.len(), 3, "answer request, then the notice request");
    let second = &requests[1];
    assert!(
        tool_result(second, "slow-1")
            .unwrap()
            .ends_with("slow work finished")
    );
    assert!(tool_result(second, "slow-2").unwrap().contains("Skipped"));
    let texts: Vec<String> = second.iter().map(text_of).collect();
    assert!(texts.iter().any(|text| text.ends_with("stop, what broke?")));
    assert!(
        !texts.iter().any(|text| text.contains("worker A")),
        "Point D must not drain notices after Point C delivered the user message"
    );
    let third: Vec<String> = requests[2].iter().map(text_of).collect();
    assert!(
        third.last().unwrap().ends_with("worker A finished task 3"),
        "{third:?}"
    );
    assert_eq!(agent.soft_interrupt_count(), 0);
}
