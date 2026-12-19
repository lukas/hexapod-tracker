.PHONY: check test camera-server uvc-check

check: test uvc-check

uvc-check:
	@if [ "$$(uname -s)" = Darwin ]; then $(MAKE) -C tools/uvc_controls check; else echo "Skipping macOS-only IOKit UVC checks on $$(uname -s)"; fi

test:
	uv run --extra dev pytest -q

camera-server:
	tools/camera_service.sh foreground
