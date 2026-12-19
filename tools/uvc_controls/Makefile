CC = clang
CFLAGS = -O2 -Wall -Wextra -Werror -Wno-deprecated-declarations
LDLIBS = -framework IOKit -framework CoreFoundation
BUILD_DIR ?= ../../.state/uvc-controls

.PHONY: all check
all: $(BUILD_DIR)/uvc-query $(BUILD_DIR)/uvc-set-verified

$(BUILD_DIR):
	mkdir -p "$@"

$(BUILD_DIR)/uvc-query: query.c uvc_darwin.c uvc_darwin.h | $(BUILD_DIR)
	$(CC) $(CFLAGS) query.c uvc_darwin.c $(LDLIBS) -o "$@"

$(BUILD_DIR)/uvc-set-verified: set.c uvc_darwin.c uvc_darwin.h | $(BUILD_DIR)
	$(CC) $(CFLAGS) set.c uvc_darwin.c $(LDLIBS) -o "$@"

$(BUILD_DIR)/uvc-test: test_controls.c uvc_darwin.c uvc_darwin.h | $(BUILD_DIR)
	$(CC) $(CFLAGS) test_controls.c $(LDLIBS) -o "$@"

check: all $(BUILD_DIR)/uvc-test
	"$(BUILD_DIR)/uvc-test"
	"$(BUILD_DIR)/uvc-set-verified" --help >/dev/null
	@if "$(BUILD_DIR)/uvc-set-verified" set gain 0; then exit 1; fi
	@if "$(BUILD_DIR)/uvc-set-verified" set exposure_auto -1; then exit 1; fi
	@if "$(BUILD_DIR)/uvc-set-verified" set exposure_auto 4294967296; then exit 1; fi
