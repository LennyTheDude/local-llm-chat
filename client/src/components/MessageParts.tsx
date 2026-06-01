import type { UIMessage } from 'ai';
import { getToolOrDynamicToolName, isToolOrDynamicToolUIPart } from 'ai';
import { MarkdownBlock } from './MarkdownBlock';
import { ToolInvocation } from './ToolInvocation';

type Props = {
  message: UIMessage;
};

export function MessageParts({ message }: Props) {
  return (
    <>
      {message.parts.map((part, index) => {
        if (part.type === 'text') {
          return <MarkdownBlock key={`${message.id}-t-${index}`} text={part.text} />;
        }
        if (isToolOrDynamicToolUIPart(part)) {
          const toolName = getToolOrDynamicToolName(part);
          return (
            <ToolInvocation
              key={`${message.id}-tool-${index}`}
              toolName={toolName}
              input={part.input}
              output={part.state === 'output-available' ? part.output : undefined}
              state={part.state}
            />
          );
        }
        return null;
      })}
    </>
  );
}
