//go:build orttest

package onnxruntime

import (
	"bytes"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"runtime"
	"strings"
	"sync"
	"testing"
)

func assertNativeBuffer(t *testing.T, opts *SessionOptions, source *sourceModelBuffer, want []byte) {
	t.Helper()
	ptr, data, err := nativeSourceBuffer(opts)
	if err != nil {
		t.Fatal(err)
	}
	if ptr != uintptr(source.data) || !bytes.Equal(data, want) {
		t.Fatalf("native pointer/bytes: %x %x; want %x %x", ptr, data, uintptr(source.data), want)
	}
}

func TestWeightlessSourceModelBufferNative(t *testing.T) {
	if APIVersion() < 29 {
		opts, err := NewSessionOptions()
		if err != nil {
			t.Fatal(err)
		}
		defer opts.Close()
		_, _, err = nativeSourceBuffer(opts)
		requireOrtCode(t, err, ErrorCodeNotImplemented)
		return
	}
	opts := bufferOptions(t)
	original := []byte{1, 2, 3, 4}
	if err := opts.SetWeightlessSourceModelBuffer(original); err != nil {
		t.Fatal(err)
	}
	original[0] = 99
	source := opts.resources.source
	assertNativeBuffer(t, opts, source, []byte{1, 2, 3, 4})
	clone, err := opts.Clone()
	if err != nil {
		t.Fatal(err)
	}
	defer clone.Close()
	if err := opts.SetWeightlessSourceModelBuffer([]byte{5, 6}); err != nil {
		t.Fatal(err)
	}
	opts.Close()
	assertNativeBuffer(t, clone, source, []byte{1, 2, 3, 4})
	for _, fromBytes := range []bool{false, true} {
		observe := func(o *SessionOptions) (*SessionOptions, error) {
			return o.cloneLockedWithRestore(func(snapshot *SessionOptions) error {
				if err := restoreSourceModelBuffer(snapshot); err != nil {
					return err
				}
				ptr, data, err := nativeSourceBuffer(snapshot)
				if err != nil {
					return err
				}
				if ptr != uintptr(source.data) || !bytes.Equal(data, []byte{1, 2, 3, 4}) {
					return fmt.Errorf("constructor native snapshot lost buffer: %x %x", ptr, data)
				}
				return nil
			}, releaseNativeOptions)
		}
		var s *Session
		if fromBytes {
			model, readErr := os.ReadFile(testdataPath("add_f32.onnx"))
			if readErr != nil {
				t.Fatal(readErr)
			}
			s, err = newSessionFromBytes(model, clone, observe)
		} else {
			s, err = newSession(testdataPath("add_f32.onnx"), clone, observe)
		}
		if err != nil {
			t.Fatal(err)
		}
		if !bytes.Equal(bufferBytes(s.resources.source), []byte{1, 2, 3, 4}) {
			t.Fatal("session lost captured storage")
		}
		s.Close()
	}
	for _, operation := range []string{"clone", "file", "bytes"} {
		sentinel := errors.New("forced buffer restoration failure")
		releases, restores := 0, 0
		failClone := func(o *SessionOptions) (*SessionOptions, error) {
			return o.cloneLockedWithRestore(func(candidate *SessionOptions) error {
				restores++
				// The clone owns a distinct native handle before restoration.
				if candidate.handle == nil || candidate.handle == o.handle {
					t.Error("invalid native clone")
				}
				return sentinel
			}, func(candidate *SessionOptions) { releases++; releaseNativeOptions(candidate) })
		}
		p, c, s := epCounts()
		refs := resourceRefCount(&source.ref)
		switch operation {
		case "clone":
			clone.mu.Lock()
			mu.Lock()
			result, callErr := failClone(clone)
			mu.Unlock()
			clone.mu.Unlock()
			err = callErr
			if result != nil {
				result.Close()
				t.Fatal("incomplete clone published")
			}
		case "file":
			result, callErr := newSession("/definitely/missing", clone, failClone)
			err = callErr
			if result != nil {
				result.Close()
				t.Fatal("session published")
			}
		case "bytes":
			result, callErr := newSessionFromBytes([]byte{1}, clone, failClone)
			err = callErr
			if result != nil {
				result.Close()
				t.Fatal("session published")
			}
		}
		if !errors.Is(err, sentinel) || releases != 1 || restores != 1 {
			t.Fatalf("%s: %v, %d restores, %d releases", operation, err, restores, releases)
		}
		if pp, cc, ss := epCounts(); pp != p || cc != c || ss != s {
			t.Fatal("restore failure changed counts")
		}
		if resourceRefCount(&source.ref) != refs {
			t.Fatal("restore failure changed references")
		}
		assertNativeBuffer(t, clone, source, []byte{1, 2, 3, 4})
		if err := clone.SetIntraOpNumThreads(1); err != nil {
			t.Fatal(err)
		}
		session, err := constructBufferSession(clone, operation == "bytes")
		if err != nil {
			t.Fatal(err)
		}
		session.Close()
	}
	clone.Close()
	if resourceRefCount(&source.ref) != 0 {
		t.Fatal("native clone leaked buffer")
	}
}

func TestWeightlessSourceModelBufferProvider(t *testing.T) {
	if APIVersion() < 29 {
		t.Skip("observer needs API 29; guards covered by native test")
	}
	if runtime.GOOS != "linux" {
		t.Skip("observer compiler flags validated only on Linux")
	}
	ccOutput, err := exec.Command("go", "env", "CC").Output()
	if err != nil {
		t.Fatalf("get cgo C compiler: %v", err)
	}
	compiler, err := splitCompilerCommand(string(ccOutput))
	if err != nil {
		t.Fatalf("parse cgo C compiler: %v", err)
	}
	library, err := buildBufferObserver(t.TempDir(), compiler)
	if err != nil {
		t.Fatal(err)
	}
	const registration = "go_buffer_observer"
	if err := RegisterExecutionProviderLibrary(registration, library); err != nil {
		t.Fatal(err)
	}
	defer func() {
		if err := UnregisterExecutionProviderLibrary(registration); err != nil {
			t.Error(err)
		}
	}()
	devices, err := GetEPDevices()
	if err != nil {
		t.Fatal(err)
	}
	var observer *EPDevice
	for _, device := range devices {
		if device.EPName() == "GoBufferObserver" {
			observer = device
		}
	}
	if observer == nil {
		t.Fatal("observer CPU device not discovered")
	}
	if observer.Device().Type() != HardwareDeviceTypeCPU {
		t.Fatal("observer did not advertise CPU")
	}
	selections := []struct {
		name  string
		apply func(*SessionOptions) error
	}{{"V2", func(o *SessionOptions) error { return o.AppendExecutionProviderV2([]*EPDevice{observer}, nil) }}}
	if APIVersion() >= policyBufferAPI {
		selections = append(selections, struct {
			name  string
			apply func(*SessionOptions) error
		}{"policy", func(o *SessionOptions) error { return o.SetEPSelectionPolicy(ExecutionProviderDevicePolicyPreferCPU) }})
	}
	for _, selection := range selections {
		for _, cloneFirst := range []bool{false, true} {
			t.Run(fmt.Sprintf("%s/clone=%t", selection.name, cloneFirst), func(t *testing.T) {
				observeSourceBuffer(t, selection.apply, cloneFirst)
			})
		}
	}
}

func observeSourceBuffer(t *testing.T, selectProvider func(*SessionOptions) error, cloneFirst bool) {
	t.Helper()
	opts, err := NewSessionOptions()
	if err != nil {
		t.Fatal(err)
	}
	defer opts.Close()
	if err := selectProvider(opts); err != nil {
		t.Fatal(err)
	}
	original := []byte{1, 2, 3, 4}
	if err := opts.SetWeightlessSourceModelBuffer(original); err != nil {
		t.Fatal(err)
	}
	original[0] = 99
	if cloneFirst {
		clone, err := opts.Clone()
		if err != nil {
			t.Fatal(err)
		}
		defer clone.Close()
		if err := opts.SetWeightlessSourceModelBuffer([]byte{5, 6}); err != nil {
			t.Fatal(err)
		}
		opts.Close()
		opts = clone
	}
	for _, fromBytes := range []bool{false, true} {
		p, c, s := epCounts()
		session, err := constructBufferSession(opts, fromBytes)
		requireOrtCode(t, err, ErrorCodeFail)
		var native *OrtError
		if !errors.As(err, &native) || !strings.HasSuffix(strings.TrimSpace(native.Msg), "GoBufferObserver length=4 bytes=01020304") {
			t.Fatalf("wrong provider observation: %q", native.Msg)
		}
		if session != nil {
			session.Close()
			t.Fatal("observer unexpectedly created session")
		}
		if pp, cc, ss := epCounts(); pp != p || cc != c || ss != s {
			t.Fatal("observer failure leaked counts")
		}
		if resourceRefCount(&opts.resources.source.ref) != 1 {
			t.Fatal("observer failure leaked buffer")
		}
	}
	if APIVersion() >= policyBufferAPI {
		return
	}
	// A conflicting constructor must stop before the observer's CreateEp sentinel.
	opts.policyAttempted = true
	for _, fromBytes := range []bool{false, true} {
		session, err := constructBufferSession(opts, fromBytes)
		requireOrtCode(t, err, ErrorCodeNotImplemented)
		if strings.Contains(err.Error(), "GoBufferObserver length") {
			t.Fatal("guard entered provider")
		}
		if session != nil {
			session.Close()
			t.Fatal("guard published session")
		}
	}
	opts.Close()
}

func TestCreationReservationRejectsMutation(t *testing.T) {
	opts, err := NewSessionOptions()
	if err != nil {
		t.Fatal(err)
	}
	defer opts.Close()
	snapshot, _, err := reserveSessionCreation(opts)
	if err != nil {
		t.Fatal(err)
	}
	defer finishSessionCreation(opts, snapshot, nil)
	if err := opts.SetIntraOpNumThreads(1); err == nil {
		t.Fatal("setter succeeded during creation")
	}
}

func TestConstructionAccess(t *testing.T) {
	for _, fromBytes := range []bool{false, true} {
		for _, closeSource := range []bool{false, true} {
			t.Run(fmt.Sprintf("bytes=%t/close=%t", fromBytes, closeSource), func(t *testing.T) {
				p, c, s := epCounts()
				opts, err := NewSessionOptions()
				if err != nil {
					t.Fatal(err)
				}
				defer opts.Close()
				if err := opts.AddConfigEntry("test.key", "value"); err != nil {
					t.Fatal(err)
				}
				opts.mu.Lock()
				mu.Lock()
				opts.protectLocked()
				mu.Unlock()
				opts.mu.Unlock()
				entered, release := make(chan struct{}), make(chan struct{})
				var once sync.Once
				unblock := func() { once.Do(func() { close(release) }) }
				defer unblock()
				type result struct {
					session *Session
					err     error
				}
				done := make(chan result, 1)
				go func() {
					session, err := constructPausedSession(opts, fromBytes, func(stage string, _ *SessionOptions) error {
						if stage == "native" {
							close(entered)
							<-release
						}
						return nil
					})
					done <- result{session, err}
				}()
				<-entered
				if err := opts.SetIntraOpNumThreads(1); !errors.Is(err, errSessionOptionsBusy) {
					t.Errorf("setter: %v", err)
				}
				if _, err := opts.GetSessionConfigEntry("test.key"); err != nil {
					t.Error(err)
				}
				if APIVersion() >= 27 {
					if _, err := opts.GetExecutionMode(); err != nil {
						t.Error(err)
					}
					if _, err := opts.IsMemPatternEnabled(); err != nil {
						t.Error(err)
					}
				}
				clone, err := opts.Clone()
				if err != nil {
					t.Error(err)
				} else {
					clone.Close()
				}
				if closeSource {
					if err := opts.Close(); err != nil {
						t.Error(err)
					}
					if err := opts.Close(); err != nil {
						t.Error(err)
					}
					if _, err := opts.Clone(); err == nil || !strings.Contains(err.Error(), "closed") {
						t.Errorf("clone after close: %v", err)
					}
					if err := opts.SetIntraOpNumThreads(1); err == nil || !strings.Contains(err.Error(), "closed") {
						t.Errorf("setter after close: %v", err)
					}
					if opts.handle == nil || !opts.protected {
						t.Error("premature release")
					}
				}
				unblock()
				got := <-done
				if got.err != nil {
					t.Fatal(got.err)
				}
				if closeSource {
					if opts.handle != nil || opts.protected {
						t.Error("deferred options release")
					}
				} else if err := opts.SetIntraOpNumThreads(1); err != nil {
					t.Error(err)
				}
				got.session.Close()
				opts.Close()
				opts.Close()
				if pp, cc, ss := epCounts(); pp != p || cc != c || ss != s {
					t.Errorf("counters: %d/%d/%d", pp, cc, ss)
				}
			})
		}
	}
}

func TestConstructionGateAndFailures(t *testing.T) {
	for _, fromBytes := range []bool{false, true} {
		for _, failure := range []string{"", "clone", "native", "inspect"} {
			t.Run(fmt.Sprintf("bytes=%t/failure=%s", fromBytes, failure), func(t *testing.T) {
				opts, err := NewSessionOptions()
				if err != nil {
					t.Fatal(err)
				}
				defer opts.Close()
				p, c, s := epCounts()
				sentinel := errors.New("injected creation failure")
				entered, release := make(chan struct{}), make(chan struct{})
				var once sync.Once
				unblock := func() { once.Do(func() { close(release) }) }
				defer unblock()
				first := make(chan error, 1)
				go func() {
					if failure == "clone" {
						var err error
						clone := func(*SessionOptions) (*SessionOptions, error) { return nil, sentinel }
						if fromBytes {
							_, err = newSessionFromBytes([]byte{1}, opts, clone)
						} else {
							_, err = newSession(testdataPath("add_f32.onnx"), opts, clone)
						}
						first <- err
						close(entered)
						return
					}
					session, err := constructPausedSession(opts, fromBytes, func(stage string, _ *SessionOptions) error {
						if stage == "native" {
							close(entered)
							<-release
						}
						if stage == failure {
							return sentinel
						}
						return nil
					})
					if session != nil {
						session.Close()
					}
					first <- err
				}()
				<-entered
				if failure != "clone" {
					waiting := make(chan struct{})
					second := make(chan error, 1)
					go func() {
						session, err := constructPausedSession(opts, fromBytes, func(stage string, _ *SessionOptions) error {
							if stage == "gate" {
								close(waiting)
							}
							return nil
						})
						if session != nil {
							session.Close()
						}
						second <- err
					}()
					<-waiting
					if opts.creationMu.TryLock() {
						opts.creationMu.Unlock()
						t.Error("construction gate not held")
					}
					select {
					case err := <-second:
						t.Fatalf("second constructor escaped gate: %v", err)
					default:
					}
					unblock()
					if err := <-second; err != nil {
						t.Error(err)
					}
				}
				err = <-first
				if failure == "" && err != nil {
					t.Error(err)
				}
				if failure != "" && !errors.Is(err, sentinel) {
					t.Errorf("injected failure: %v", err)
				}
				if err := opts.SetIntraOpNumThreads(1); err != nil {
					t.Error(err)
				}
				next, err := NewSession(testdataPath("add_f32.onnx"), opts)
				if err != nil {
					t.Fatal(err)
				}
				next.Close()
				if pp, cc, ss := epCounts(); pp != p || cc != c || ss != s {
					t.Error("unbalanced counters")
				}
			})
		}
	}
}

func TestConstructionNilOptions(t *testing.T) {
	for _, fromBytes := range []bool{false, true} {
		entered := make(chan *SessionOptions)
		release := make(chan struct{})
		done := make(chan error, 1)
		go func() {
			session, err := constructPausedSession(nil, fromBytes, func(stage string, o *SessionOptions) error {
				if stage == "native" {
					entered <- o
					<-release
				}
				return nil
			})
			if session != nil {
				session.Close()
			}
			done <- err
		}()
		source := <-entered
		if err := source.SetIntraOpNumThreads(1); !errors.Is(err, errSessionOptionsBusy) {
			t.Errorf("nil options reservation: %v", err)
		}
		close(release)
		if err := <-done; err != nil {
			t.Fatal(err)
		}
		if source.handle != nil || source.creating {
			t.Fatal("default options leaked")
		}
	}
}

func TestConstructionCloseOnFailure(t *testing.T) {
	for _, fromBytes := range []bool{false, true} {
		for _, failure := range []string{"native", "inspect"} {
			t.Run(fmt.Sprintf("bytes=%t/%s", fromBytes, failure), func(t *testing.T) {
				p, c, s := epCounts()
				opts, err := NewSessionOptions()
				if err != nil {
					t.Fatal(err)
				}
				defer opts.Close()
				sentinel := errors.New("injected failure after close")
				entered, release := make(chan struct{}), make(chan struct{})
				done := make(chan error, 1)
				go func() {
					_, err := constructPausedSession(opts, fromBytes, func(stage string, _ *SessionOptions) error {
						if stage == "native" {
							close(entered)
							<-release
						}
						if stage == failure {
							return sentinel
						}
						return nil
					})
					done <- err
				}()
				<-entered
				if err := opts.Close(); err != nil {
					t.Error(err)
				}
				if opts.handle == nil {
					t.Error("premature release")
				}
				close(release)
				if err := <-done; !errors.Is(err, sentinel) {
					t.Error(err)
				}
				opts.Close()
				if opts.handle != nil {
					t.Fatal("failed creation leaked source")
				}
				if pp, cc, ss := epCounts(); pp != p || cc != c || ss != s {
					t.Fatal("failed creation leaked counters")
				}
			})
		}
	}
}
