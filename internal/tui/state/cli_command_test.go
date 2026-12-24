// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package state

import (
	"context"
	"runtime"
	"strings"
	"sync"
	"testing"
	"time"
)

func shellRunner(t *testing.T) subprocessCommandRunner {
	t.Helper()
	if runtime.GOOS == "windows" {
		t.Skip("/bin/sh is not available on Windows")
	}
	return subprocessCommandRunner{Binary: "/bin/sh", BaseArgs: []string{"-c"}}
}

func TestSubprocessCommandRunnerDeliversAllStderrOfSuccessfulCommand(t *testing.T) {
	runner := shellRunner(t)
	var lines int
	slowProgress := func(string) {
		lines++
		time.Sleep(time.Millisecond)
	}

	out, err := runner.Run(context.Background(), slowProgress,
		`i=0; while [ $i -lt 200 ]; do echo "progress $i" >&2; i=$((i+1)); done; echo '{"ok":true}'`)
	if err != nil {
		t.Fatalf("Run() error = %v, want nil for an exit-0 command", err)
	}
	if lines != 200 {
		t.Fatalf("progress lines = %d, want 200", lines)
	}
	if got := strings.TrimSpace(string(out)); got != `{"ok":true}` {
		t.Fatalf("stdout = %q, want {\"ok\":true}", got)
	}
}

func TestSubprocessCommandRunnerExitZeroWithStderrNeverFails(t *testing.T) {
	runner := shellRunner(t)
	for i := 0; i < 300; i++ {
		if _, err := runner.Run(context.Background(), nil, `echo warn >&2; echo '{"state":"running"}'`); err != nil {
			t.Fatalf("run %d: Run() error = %v, want nil for an exit-0 command", i, err)
		}
	}
}

func TestSubprocessCommandRunnerStreamingDeliversStdoutAndStderr(t *testing.T) {
	runner := shellRunner(t)
	var mu sync.Mutex
	var seen []string
	progress := func(line string) {
		mu.Lock()
		defer mu.Unlock()
		seen = append(seen, line)
	}

	out, err := runner.RunStreaming(context.Background(), progress,
		`echo out1; echo err1 >&2; echo '   '; printf 'tail-without-newline'`)
	if err != nil {
		t.Fatalf("RunStreaming() error = %v", err)
	}
	// Every stdout line is kept, including a whitespace-only one and an
	// unterminated final line.
	if got, want := string(out), "out1\n   \ntail-without-newline\n"; got != want {
		t.Fatalf("stdout = %q, want %q", got, want)
	}
	// Progress reports non-blank lines from both streams, never blank ones.
	mu.Lock()
	defer mu.Unlock()
	for _, line := range seen {
		if strings.TrimSpace(line) == "" {
			t.Fatalf("progress reported a blank line: %q", seen)
		}
	}
	joined := strings.Join(seen, "|")
	for _, want := range []string{"out1", "err1", "tail-without-newline"} {
		if !strings.Contains(joined, want) {
			t.Fatalf("progress %q is missing %q", joined, want)
		}
	}
}

func TestSubprocessCommandRunnerFailureReportsStderr(t *testing.T) {
	runner := shellRunner(t)
	out, err := runner.Run(context.Background(), nil, `echo partial; echo broken >&2; exit 3`)
	if err == nil {
		t.Fatal("Run() error = nil, want exit status error")
	}
	if !strings.Contains(err.Error(), "exit status 3") || !strings.Contains(err.Error(), "broken") {
		t.Fatalf("Run() error = %q, want exit status and stderr detail", err)
	}
	if got := strings.TrimSpace(string(out)); got != "partial" {
		t.Fatalf("stdout = %q, want partial", got)
	}
}

func TestSubprocessCommandRunnerCancelReturnsWhenDescendantKeepsPipeOpen(t *testing.T) {
	runner := shellRunner(t)
	ctx, cancel := context.WithTimeout(context.Background(), 300*time.Millisecond)
	defer cancel()

	start := time.Now()
	_, err := runner.Run(ctx, nil, `sleep 8 & wait`)
	elapsed := time.Since(start)

	if err == nil {
		t.Fatal("Run() error = nil, want an error after the context deadline")
	}
	if elapsed > 5*time.Second {
		t.Fatalf("Run() returned after %s, want it to return shortly after the 300ms deadline", elapsed)
	}
}

func TestSubprocessCommandRunnerSucceedsWhenDescendantOutlivesCommand(t *testing.T) {
	runner := shellRunner(t)

	start := time.Now()
	out, err := runner.Run(context.Background(), nil, `sleep 8 & echo '{"started":true}'`)
	elapsed := time.Since(start)

	if err != nil {
		t.Fatalf("Run() error = %v, want nil: the command itself exited 0", err)
	}
	if got := strings.TrimSpace(string(out)); got != `{"started":true}` {
		t.Fatalf("stdout = %q, want {\"started\":true}", got)
	}
	if elapsed > 5*time.Second {
		t.Fatalf("Run() returned after %s, want it not to wait for the background process", elapsed)
	}
}
