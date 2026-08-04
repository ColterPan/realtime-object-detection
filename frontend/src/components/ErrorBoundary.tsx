/**
 * Top-level error boundary.
 *
 * Without one, a render-time exception unmounts the whole React tree and the
 * user is left staring at a blank white page with no indication anything went
 * wrong. Error boundaries must be class components -- there is still no hook
 * equivalent for componentDidCatch.
 */

import { Component, type ErrorInfo, type ReactNode } from 'react';

interface Props {
  children: ReactNode;
}

interface State {
  error: Error | null;
}

export class ErrorBoundary extends Component<Props, State> {
  override state: State = { error: null };

  static getDerivedStateFromError(error: Error): State {
    return { error };
  }

  override componentDidCatch(error: Error, info: ErrorInfo): void {
    // Console is the only sink available client-side in Phase 1. When a
    // frontend error reporter is added, this is the single place to wire it.
    console.error('Unhandled render error:', error, info.componentStack);
  }

  override render(): ReactNode {
    const { error } = this.state;
    if (!error) return this.props.children;

    return (
      <div className="app">
        <div className="alert alert--error" role="alert">
          <strong>Something broke in the interface.</strong>
          <p>{error.message}</p>
          <button type="button" onClick={() => this.setState({ error: null })}>
            Try again
          </button>
        </div>
      </div>
    );
  }
}
