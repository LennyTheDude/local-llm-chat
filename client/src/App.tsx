import { useChat } from '@ai-sdk/react';
import { DefaultChatTransport } from 'ai';
import { useCallback, useState } from 'react';
import { MessageParts } from './components/MessageParts';
import { useScrollToBottom } from './hooks/useScrollToBottom';

export default function App() {
  const [input, setInput] = useState('');

  const { messages, sendMessage, status, error, stop } = useChat({
    transport: new DefaultChatTransport({
      api: '/api/chat/stream',
    }),
  });

  const last = messages[messages.length - 1];
  const streamedChars =
    last?.parts?.reduce((acc, p) => {
      if (p.type === 'text') {
        return acc + p.text.length;
      }
      return acc;
    }, 0) ?? 0;

  const scrollRef = useScrollToBottom<HTMLDivElement>({
    messageCount: messages.length,
    streamedChars,
    status,
  });

  const submit = useCallback(() => {
    const trimmed = input.trim();
    if (!trimmed || status !== 'ready') {
      return;
    }
    sendMessage({ text: trimmed });
    setInput('');
  }, [input, sendMessage, status]);

  const onSubmit = useCallback(
    (e: React.FormEvent) => {
      e.preventDefault();
      submit();
    },
    [submit],
  );

  const busy = status === 'submitted' || status === 'streaming';

  return (
    <div className="app-shell">
      <header className="app-header">
        <h1>MLX Local Chat</h1>
        <span className="badge">Qwen2.5 · Apple Silicon · Hugging Face</span>
      </header>

      {error ? (
        <div className="error-banner" role="alert">
          {error.message || 'Request failed. Is the FastAPI server running on port 8000?'}
        </div>
      ) : null}

      <div className="messages" ref={scrollRef}>
        {messages.map((m) => (
          <div key={m.id} className="message-row">
            <div className="message-meta">{m.role}</div>
            <div className={`bubble ${m.role}`}>
              <MessageParts message={m} />
            </div>
          </div>
        ))}
      </div>

      <footer className="composer">
        <form onSubmit={onSubmit}>
          <div className="composer-inner">
            <textarea
              value={input}
              onChange={(e) => setInput(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === 'Enter' && !e.shiftKey) {
                  e.preventDefault();
                  submit();
                }
              }}
              placeholder="Message your local model… (Shift+Enter for newline)"
              rows={3}
              disabled={status !== 'ready'}
              aria-label="Chat input"
            />
            {busy ? (
              <button type="button" onClick={() => void stop()}>
                Stop
              </button>
            ) : (
              <button type="submit" disabled={!input.trim() || status !== 'ready'}>
                Send
              </button>
            )}
          </div>
          <div className="status-line">
            {status === 'submitted' ? 'Waiting for first token…' : null}
            {status === 'streaming' ? 'Streaming…' : null}
            {status === 'ready' ? 'Ready.' : null}
            {status === 'error' ? 'Error state.' : null}
          </div>
        </form>
      </footer>
    </div>
  );
}
