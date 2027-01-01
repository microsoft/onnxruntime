//go:build orttest

package onnxruntime

import (
	"os"
)

func constructPausedSession(opts *SessionOptions, fromBytes bool, hook func(string, *SessionOptions) error) (*Session, error) {
	if fromBytes {
		model, err := os.ReadFile(testdataPath("add_f32.onnx"))
		if err != nil {
			return nil, err
		}
		return newSessionFromBytes(model, opts, (*SessionOptions).cloneLocked, hook)
	}
	return newSession(testdataPath("add_f32.onnx"), opts, (*SessionOptions).cloneLocked, hook)
}
