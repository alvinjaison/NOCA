// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package state

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os/exec"
	"strings"
	"time"
)

const cliCommandRunnerNotConfigured = "CLI command runner is not configured"

type commandRunner interface {
	Run(context.Context, ProgressFunc, ...string) ([]byte, error)
}

type stdinCommandRunner interface {
	RunWithStdin(context.Context, ProgressFunc, string, ...string) ([]byte, error)
}

type streamingCommandRunner interface {
	RunStreaming(context.Context, ProgressFunc, ...string) ([]byte, error)
}

type subprocessCommandRunner struct {
	Binary   string
	BaseArgs []string
}

func (r subprocessCommandRunner) Run(ctx context.Context, progress ProgressFunc, args ...string) ([]byte, error) {
	return r.run(ctx, progress, false, "", args...)
}

func (r subprocessCommandRunner) RunWithStdin(ctx context.Context, progress ProgressFunc, stdin string, args ...string) ([]byte, error) {
	return r.run(ctx, progress, false, stdin, args...)
}

func (r subprocessCommandRunner) RunStreaming(ctx context.Context, progress ProgressFunc, args ...string) ([]byte, error) {
	return r.run(ctx, progress, true, "", args...)
}

func (r subprocessCommandRunner) run(ctx context.Context, progress ProgressFunc, streamStdout bool, stdin string, args ...string) ([]byte, error) {
	if strings.TrimSpace(r.Binary) == "" {
		return nil, fmt.Errorf("noca binary path is empty")
	}
	fullArgs := append(append([]string{}, r.BaseArgs...), args...)
	cmd := exec.CommandContext(ctx, r.Binary, fullArgs...)
	if stdin != "" {
		cmd.Stdin = strings.NewReader(stdin)
	}

	// Give os/exec the writers instead of reading StdoutPipe/StderrPipe here.
	// os/exec then copies the streams itself and Wait returns only after the
	// copies finish. Reading a pipe concurrently with Wait is incorrect,
	// because Wait closes the pipe and can drop output or fail a command that
	// exited 0.
	var stdout bytes.Buffer
	var stderr strings.Builder
	stderrLines := &commandLineWriter{progress: progress, output: &stderr}
	cmd.Stderr = stderrLines
	var stdoutLines *commandLineWriter
	if streamStdout {
		stdoutLines = &commandLineWriter{progress: progress, output: &stdout}
		cmd.Stdout = stdoutLines
	} else {
		cmd.Stdout = &stdout
	}
	// A descendant that inherited stdout or stderr can keep the pipes open
	// after the command exits or is cancelled. Bound how long Wait waits for it.
	cmd.WaitDelay = commandWaitDelay

	if err := cmd.Start(); err != nil {
		return nil, err
	}
	waitErr := cmd.Wait()
	stderrLines.flush()
	if stdoutLines != nil {
		stdoutLines.flush()
	}
	// ErrWaitDelay is only reported when the command itself exited 0 and a
	// descendant still held a pipe, so the command succeeded.
	if errors.Is(waitErr, exec.ErrWaitDelay) {
		waitErr = nil
	}
	if waitErr != nil {
		return stdout.Bytes(), commandWaitError(fullArgs, waitErr, stderr.String(), stdout.String())
	}
	return stdout.Bytes(), nil
}

// commandWaitDelay is how long to wait for a command's output pipes to close
// after it exits or is cancelled.
const commandWaitDelay = 2 * time.Second

// commandLineWriter splits a command's output into lines. Each non-blank line
// is reported to progress, and every line is appended to output with a
// trailing newline.
type commandLineWriter struct {
	progress ProgressFunc
	output   io.Writer
	pending  []byte
}

func (w *commandLineWriter) Write(p []byte) (int, error) {
	w.pending = append(w.pending, p...)
	consumed := 0
	for {
		end := bytes.IndexByte(w.pending[consumed:], '\n')
		if end < 0 {
			break
		}
		w.emit(w.pending[consumed : consumed+end])
		consumed += end + 1
	}
	if consumed > 0 {
		w.pending = append(w.pending[:0], w.pending[consumed:]...)
	}
	return len(p), nil
}

// flush emits a final line that was not terminated by a newline.
func (w *commandLineWriter) flush() {
	if len(w.pending) > 0 {
		w.emit(w.pending)
		w.pending = nil
	}
}

func (w *commandLineWriter) emit(raw []byte) {
	line := strings.TrimSuffix(string(raw), "\r")
	if strings.TrimSpace(line) != "" && w.progress != nil {
		w.progress(line)
	}
	_, _ = io.WriteString(w.output, line)
	_, _ = io.WriteString(w.output, "\n")
}

func commandWaitError(fullArgs []string, waitErr error, stderr, stdout string) error {
	detail := strings.TrimSpace(stderr)
	if detail == "" {
		detail = strings.TrimSpace(stdout)
	}
	if detail != "" {
		return fmt.Errorf("noca %s failed: %w: %s", strings.Join(fullArgs, " "), waitErr, detail)
	}
	return fmt.Errorf("noca %s failed: %w", strings.Join(fullArgs, " "), waitErr)
}

func (b *CLIBackend) runCLIJSON(ctx context.Context, progress ProgressFunc, out any, args ...string) error {
	return b.runCLIJSONWithGlobalOutput(ctx, progress, out, args...)
}

func (b *CLIBackend) runCLI(ctx context.Context, progress ProgressFunc, args ...string) ([]byte, error) {
	if b == nil || b.Commands == nil {
		return nil, errors.New(cliCommandRunnerNotConfigured)
	}
	return b.Commands.Run(ctx, progress, args...)
}

func (b *CLIBackend) runCLIWithStdin(ctx context.Context, progress ProgressFunc, stdin string, args ...string) ([]byte, error) {
	if b == nil || b.Commands == nil {
		return nil, errors.New(cliCommandRunnerNotConfigured)
	}
	runner, ok := b.Commands.(stdinCommandRunner)
	if !ok {
		return nil, fmt.Errorf("CLI command runner does not support stdin")
	}
	return runner.RunWithStdin(ctx, progress, stdin, args...)
}

func (b *CLIBackend) runCLIStreaming(ctx context.Context, progress ProgressFunc, args ...string) ([]byte, error) {
	if b == nil || b.Commands == nil {
		return nil, errors.New(cliCommandRunnerNotConfigured)
	}
	if runner, ok := b.Commands.(streamingCommandRunner); ok {
		return runner.RunStreaming(ctx, progress, args...)
	}
	return b.Commands.Run(ctx, progress, args...)
}

func (b *CLIBackend) runCLIJSONWithGlobalOutput(ctx context.Context, progress ProgressFunc, out any, args ...string) error {
	if b == nil || b.Commands == nil {
		return errors.New(cliCommandRunnerNotConfigured)
	}
	fullArgs := append([]string{"--output", "json"}, args...)
	data, err := b.Commands.Run(ctx, progress, fullArgs...)
	if err != nil {
		return err
	}
	if err := json.Unmarshal(data, out); err != nil {
		return fmt.Errorf("decode noca %s JSON: %w: %s", strings.Join(args, " "), err, strings.TrimSpace(string(data)))
	}
	return nil
}
