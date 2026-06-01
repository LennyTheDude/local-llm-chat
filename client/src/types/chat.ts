/**
 * Client-side chat types. The wire format follows the Vercel AI SDK `UIMessage`
 * shape produced by `useChat` and consumed by the FastAPI `/chat/stream` route.
 */
export type { UIMessage } from 'ai';
