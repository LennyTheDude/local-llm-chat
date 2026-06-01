type Props = {
  toolName: string;
  input: unknown;
  output?: unknown;
  state?: string;
};

export function ToolInvocation({ toolName, input, output, state }: Props) {
  return (
    <details className="tool-block" open>
      <summary>
        Tool: <strong>{toolName}</strong>
        {state ? ` (${state})` : ''}
      </summary>
      <div>
        <div>Input</div>
        <pre>{JSON.stringify(input, null, 2)}</pre>
        {output !== undefined ? (
          <>
            <div>Output</div>
            <pre>{JSON.stringify(output, null, 2)}</pre>
          </>
        ) : null}
      </div>
    </details>
  );
}
