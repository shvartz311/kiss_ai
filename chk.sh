ls -la /home/ubuntu/.config/scout/tls/; grep -c "host 127.0.0.1" /home/ubuntu/.config/systemd/user/scout-vllm.service; pgrep -fa "s10s_run" | head -3
