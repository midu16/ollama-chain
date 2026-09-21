// Package v1alpha1 holds the GroupVersion registration for ai.midu.io.
package v1alpha1

import (
	"k8s.io/apimachinery/pkg/runtime/schema"
	"sigs.k8s.io/controller-runtime/pkg/scheme"
)

var (
	// GroupVersion is the group and version for this API.
	GroupVersion = schema.GroupVersion{Group: "ai.midu.io", Version: "v1alpha1"}

	// SchemeBuilder registers kinds into the controller scheme.
	SchemeBuilder = &scheme.Builder{GroupVersion: GroupVersion}

	// AddToScheme applies all types to a scheme.
	AddToScheme = SchemeBuilder.AddToScheme
)
