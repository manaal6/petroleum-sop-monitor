# Oracle Always Free deployment

This site runs the FastAPI app with the **ONNX Runtime** backend on CPU. That
keeps the VM image light (no PyTorch/Ultralytics training stack) and needs only
the exported model `models/sop_yolo_best_v4.onnx`.

## 1. Create the VM (OCI Console)

1. Open **Compute -> Instances -> Create instance**.
2. Name: `gopetrol-sop`.
3. Image: **Canonical Ubuntu 22.04** (24.04 also works).
4. Shape: **Ampere A1 Flex (Always Free eligible)**, start with 2 OCPU /
   12 GB (or 4 OCPU / 24 GB). If Oracle says "out of capacity", try another
   availability domain or 1 OCPU / 6 GB. `VM.Standard.E2.1.Micro` (1 GB RAM) is
   a last resort and will be slow; add swap if you use it.
5. Networking: create/use a VCN with a **public subnet** and **assign a public
   IPv4 address**. In the subnet's Security List add an ingress rule:
   `0.0.0.0/0`, TCP, destination port **80**.
6. SSH keys: choose **Paste public keys** and paste:

```text
ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIDKZeDk8RCi67pPLNHu/YQS+hnVZhW+Y5G9RvJIudTcq gopetrol-oracle
```

7. Create the instance and wait for **RUNNING**. Copy the **Public IP address**.

## 2. Deploy from the Windows workstation

Replace `VM_IP` with the public IP:

```powershell
$ip = "VM_IP"
scp -i "$env:USERPROFILE\.ssh\gopetrol_oracle" models\sop_yolo_best_v4.onnx "ubuntu@${ip}:/home/ubuntu/sop_yolo_best_v4.onnx"
ssh -i "$env:USERPROFILE\.ssh\gopetrol_oracle" "ubuntu@${ip}" "git clone --depth 1 https://github.com/manaal6/go-petroleum-sop-monitor.git /tmp/gopetrol-repo && sudo GOPETROL_ONNX_PATH=/home/ubuntu/sop_yolo_best_v4.onnx bash /tmp/gopetrol-repo/scripts/oracle_vm_setup.sh"
```

On Oracle Linux images use `opc@` instead of `ubuntu@`.

The setup script:

- installs Python/venv, Git, FFmpeg and OpenCV runtime libraries;
- clones/updates the public GitHub repo into `/opt/gopetrol/app`;
- installs `requirements-serve.txt` (including `onnxruntime`, no PyTorch);
- writes and starts the `gopetrol` systemd service on port **80**;
- opens the VM firewall and checks `http://127.0.0.1/health`.

## 3. Verify

```powershell
curl.exe "http://${ip}/health"
curl.exe -I "http://${ip}/"
```

The public submission URL is `http://<public-ip>/` (port 80).

> The temporary Tunnelmole URL depends on the laptop and is not permanent.
> The Oracle URL stays up as long as the Always Free VM is running and is
> independent of this workstation.
