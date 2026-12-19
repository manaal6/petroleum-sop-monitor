"""Provision an Always Free Oracle Cloud VM and print its public IP."""

from __future__ import annotations

import json
import os
import pathlib
import subprocess
import sys

os.environ["OCI_CLI_SUPPRESS_FILE_PERMISSIONS_WARNING"] = "True"

CFG_PATH = pathlib.Path.home() / ".oci" / "config"
SSH_PUB = pathlib.Path.home() / ".ssh" / "gopetrol_oracle.pub"


def oci(*args: str) -> dict:
    cmd = ["oci", *args, "--output", "json"]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"OCI failed: {' '.join(cmd)}\n{res.stderr}")
    return json.loads(res.stdout) if res.stdout.strip() else {}


def main() -> None:
    cfg = CFG_PATH.read_text(encoding="utf-8")
    tenancy = [l.split("=", 1)[1].strip() for l in cfg.splitlines() if l.startswith("tenancy=")][0]
    ad = oci("iam", "availability-domain", "list", "-c", tenancy)["data"][0]["name"]
    print(f"Using AD: {ad}")

    # 1. VCN
    vcn = oci(
        "network", "vcn", "create",
        "-c", tenancy,
        "--cidr-block", "10.0.0.0/16",
        "--display-name", "gopetrol-vcn",
        "--dns-label", "gopetrolvcn",
        "--wait-for-state", "AVAILABLE",
    )["data"]
    vcn_id = vcn["id"]
    print(f"VCN: {vcn_id}")

    # 2. Internet Gateway
    igw = oci(
        "network", "internet-gateway", "create",
        "-c", tenancy,
        "--vcn-id", vcn_id,
        "--is-enabled", "true",
        "--display-name", "gopetrol-igw",
        "--wait-for-state", "AVAILABLE",
    )["data"]
    igw_id = igw["id"]

    # 3. Route Table
    rt_id = vcn["default-route-table-id"]
    oci(
        "network", "route-table", "update",
        "--rt-id", rt_id,
        "--route-rules", json.dumps([{
            "destination": "0.0.0.0/0",
            "destinationType": "CIDR_BLOCK",
            "networkEntityId": igw_id,
        }]),
        "--force",
    )

    # 4. Security List (allow 22 and 80)
    sl_id = vcn["default-security-list-id"]
    oci(
        "network", "security-list", "update",
        "--security-list-id", sl_id,
        "--ingress-security-rules", json.dumps([
            {"protocol": "6", "source": "0.0.0.0/0", "tcpOptions": {"destinationPortRange": {"min": 22, "max": 22}}},
            {"protocol": "6", "source": "0.0.0.0/0", "tcpOptions": {"destinationPortRange": {"min": 80, "max": 80}}},
        ]),
        "--force",
    )

    # 5. Public Subnet
    subnet = oci(
        "network", "subnet", "create",
        "-c", tenancy,
        "--vcn-id", vcn_id,
        "--cidr-block", "10.0.0.0/24",
        "--display-name", "gopetrol-subnet",
        "--dns-label", "gopetrolsub",
        "--wait-for-state", "AVAILABLE",
    )["data"]
    subnet_id = subnet["id"]
    print(f"Subnet: {subnet_id}")

    # 6. Try A1.Flex first, fallback to E2.1.Micro
    for shape, shape_cfg in [
        ("VM.Standard.A1.Flex", {"ocpus": 2, "memoryInGBs": 12}),
        ("VM.Standard.E2.1.Micro", None),
    ]:
        imgs = oci(
            "compute", "image", "list",
            "-c", tenancy,
            "--operating-system", "Canonical Ubuntu",
            "--operating-system-version", "22.04",
            "--shape", shape,
            "--sort-by", "TIMECREATED",
            "--sort-order", "DESC",
        ).get("data", [])
        if not imgs:
            continue
        img_id = imgs[0]["id"]
        print(f"Trying {shape} with image {imgs[0]['display-name']}...")
        args = [
            "compute", "instance", "launch",
            "-c", tenancy,
            "--availability-domain", ad,
            "--display-name", "gopetrol-sop",
            "--shape", shape,
            "--image-id", img_id,
            "--subnet-id", subnet_id,
            "--assign-public-ip", "true",
            "--ssh-authorized-keys-file", str(SSH_PUB),
            "--wait-for-state", "RUNNING",
        ]
        if shape_cfg:
            args.extend(["--shape-config", json.dumps(shape_cfg)])
        try:
            inst = oci(*args)["data"]
            vnics = oci("compute", "vnic-attachment", "list", "-c", tenancy, "--instance-id", inst["id"])["data"]
            vnic = oci("network", "vnic", "get", "--vnic-id", vnics[0]["vnic-id"])["data"]
            print(f"SUCCESS! Shape={shape} PublicIP={vnic['public-ip']}")
            return
        except RuntimeError as exc:
            print(f"Failed {shape}: {exc}", file=sys.stderr)

    sys.exit(1)


if __name__ == "__main__":
    main()
