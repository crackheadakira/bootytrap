// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

// Stub header to satisfy d3d12.h include
#pragma once
// Bootytrap: IUnknown with the RPC basics, so a d3d12.h included first sees it (DirectX-Headers expects
// wsl/winadapter.h before it).
#include "unknwn.h"
