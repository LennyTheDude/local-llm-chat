import { useEffect, useRef } from 'react';

/**
 * Keeps the message list scrolled to the bottom while streaming or when new
 * messages arrive (ChatGPT-style).
 */
export function useScrollToBottom<T extends HTMLElement>(deps: {
  messageCount: number;
  streamedChars: number;
  status: string;
}) {
  const ref = useRef<T | null>(null);

  useEffect(() => {
    const el = ref.current;
    if (!el) {
      return;
    }
    const distanceFromBottom = el.scrollHeight - el.scrollTop - el.clientHeight;
    const nearBottom = distanceFromBottom < 140;
    if (nearBottom || deps.status === 'streaming' || deps.status === 'submitted') {
      el.scrollTop = el.scrollHeight;
    }
  }, [deps.messageCount, deps.streamedChars, deps.status]);

  return ref;
}
