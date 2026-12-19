"""Provision an Always Free Oracle Cloud VM and start the GoPetrol app on port 80."""

from __future__ import annotations

import base64
import json
import os
import pathlib
import time

import oci
from oci.config import from_file

REPO_URL = "https://github.com/manaal6/petroleum-sop-monitor.git"
SSH_PUB = pathlib.Path.home() / ".ssh" / "gopetrol_oracle.pub"
STATE_PATH = pathlib.Path(__file__).resolve().parents[1] / "runs" / "oci_state.json"

CLOUD_INIT = """#!/bin/bash
set -euxo pipefail
exec > /var/log/gopetrol-init.log 2>&1

export DEBIAN_FRONTEND=noninteractive
apt-get update -y
apt-get install -y ca-certificates curl git docker.io
systemctl enable --now docker

# Add swap so small Always Free shapes can build/run the image.
if [ ! -f /swapfile ]; then
  fallocate -l 2G /swapfile || dd if=/dev/zero of=/swapfile bs=1M count=2048
  chmod 600 /swapfile
  mkswap /swapfile
  swapon /swapfile
  echo '/swapfile none swap sw 0 0' >> /etc/fstab
fi

cd /opt
rm -rf gopetrol
GIT_TERMINAL_PROMPT=0 git clone --depth 1 %(repo)s gopetrol
cd gopetrol

docker build -t gopetrol-api:latest .
docker rm -f gopetrol-api || true
docker run -d --name gopetrol-api --restart unless-stopped \
  -p 80:8000 \
  -e GOPETROL_INFERENCE_BACKEND=onnx \
  -e GOPETROL_DEMO_IMGSZ=640 \
  -e GOPETROL_DEMO_MAX_SECONDS=15 \
  -e GOPETROL_DEMO_SAMPLE_INTERVAL_S=1.0 \
  -e GOPETROL_MAX_UPLOAD_MB=100 \
  -e OMP_NUM_THREADS=1 \
  -e OPENBLAS_NUM_THREADS=1 \
  -e MKL_NUM_THREADS=1 \
  gopetrol-api:latest

docker ps
curl -fsS http://127.0.0.1/api/info || true
"""


def get_or_create_vcn(vnet: oci.core.VirtualNetworkClient, compartment: str):
    for vcn in vnet.list_vcns(compartment_id=compartment).data:
        if vcn.display_name == "gopetrol-vcn":
            return vcn
    return vnet.create_vcn(
        oci.core.models.CreateVcnDetails(
            compartment_id=compartment,
            cidr_block="10.0.0.0/16",
            display_name="gopetrol-vcn",
            dns_label="gopetrolvcn",
        )
    ).data


def get_or_create_igw(vnet: oci.core.VirtualNetworkClient, compartment: str, vcn_id: str):
    for igw in vnet.list_internet_gateways(compartment_id=compartment, vcn_id=vcn_id).data:
        if igw.display_name == "gopetrol-igw":
            return igw
    return vnet.create_internet_gateway(
        oci.core.models.CreateInternetGatewayDetails(
            compartment_id=compartment,
            vcn_id=vcn_id,
            display_name="gopetrol-igw",
            is_enabled=True,
        )
    ).data


def get_or_create_subnet(vnet: oci.core.VirtualNetworkClient, compartment: str, vcn_id: str):
    for subnet in vnet.list_subnets(compartment_id=compartment, vcn_id=vcn_id).data:
        if subnet.display_name == "gopetrol-subnet":
            return subnet
    return vnet.create_subnet(
        oci.core.models.CreateSubnetDetails(
            compartment_id=compartment,
            vcn_id=vcn_id,
            cidr_block="10.0.0.0/24",
            display_name="gopetrol-subnet",
            dns_label="gopetrolsub",
        )
    ).data


def ensure_network(vnet: oci.core.VirtualNetworkClient, compartment: str):
    vcn = get_or_create_vcn(vnet, compartment)
    igw = get_or_create_igw(vnet, compartment, vcn.id)

    rt = vnet.get_route_table(vcn.default_route_table_id).data
    rules = [
        oci.core.models.RouteRule(
            destination="0.0.0.0/0",
            destination_type="CIDR_BLOCK",
            network_entity_id=igw.id,
        )
    ]
    if not any(r.destination == "0.0.0.0/0" for r in rt.route_rules):
        vnet.update_route_table(
            rt.id,
            oci.core.models.UpdateRouteTableDetails(route_rules=rules),
        )

    sl = vnet.get_security_list(vcn.default_security_list_id).data
    ingress = [
        oci.core.models.IngressSecurityRule(
            protocol="6",
            source="0.0.0.0/0",
            tcp_options=oci.core.models.TcpOptions(
                destination_port_range=oci.core.models.PortRange(min=22, max=22)
            ),
        ),
        oci.core.models.IngressSecurityRule(
            protocol="6",
            source="0.0.0.0/0",
            tcp_options=oci.core.models.TcpOptions(
                destination_port_range=oci.core.models.PortRange(min=80, max=80)
            ),
        ),
    ]
    vnet.update_security_list(
        sl.id,
        oci.core.models.UpdateSecurityListDetails(ingress_security_rules=ingress),
    )

    subnet = get_or_create_subnet(vnet, compartment, vcn.id)
    return vcn, subnet


def image_for(compute: oci.core.ComputeClient, compartment: str, shape: str):
    images = compute.list_images(
        compartment_id=compartment,
        operating_system="Canonical Ubuntu",
        shape=shape,
        sort_by="TIMECREATED",
        sort_order="DESC",
    ).data
    if not images:
        raise RuntimeError(f"No Canonical Ubuntu image for {shape}")
    return images[0]


def launch(compute: oci.core.ComputeClient, compartment: str, ad: str, subnet_id: str):
    pubkey = SSH_PUB.read_text(encoding="utf-8").strip()
    user_data = base64.b64encode((CLOUD_INIT % {"repo": REPO_URL}).encode("utf-8")).decode("ascii")
    metadata = {"ssh_authorized_keys": pubkey, "user_data": user_data}

    attempts = [
        ("VM.Standard.E2.1.Micro", None),
        ("VM.Standard.A1.Flex", {"ocpus": 1.0, "memory_in_gbs": 6.0}),
    ]
    max_attempts = max(1, int(os.environ.get("GOPETROL_OCI_ATTEMPTS", "20")))
    retry_wait = max(0, int(os.environ.get("GOPETROL_OCI_WAIT", "30")))
    last_exc = None
    for attempt_no in range(max_attempts):
        for shape, shape_cfg in attempts:
            try:
                image = image_for(compute, compartment, shape)
                details = oci.core.models.LaunchInstanceDetails(
                    compartment_id=compartment,
                    availability_domain=ad,
                    display_name="gopetrol-sop",
                    shape=shape,
                    shape_config=(
                        oci.core.models.LaunchInstanceShapeConfigDetails(**shape_cfg)
                        if shape_cfg
                        else None
                    ),
                    source_details=oci.core.models.InstanceSourceViaImageDetails(image_id=image.id),
                    subnet_id=subnet_id,
                    create_vnic_details=oci.core.models.CreateVnicDetails(assign_public_ip=True),
                    metadata=metadata,
                )
                print(f"Attempt {attempt_no + 1}: trying {shape} {shape_cfg or ''} image={image.display_name}...")
                inst = compute.launch_instance(details).data
                inst = oci.wait_until(
                    compute,
                    compute.get_instance(inst.id),
                    "lifecycle_state",
                    "RUNNING",
                    max_wait_seconds=600,
                ).data
                return inst, shape
            except Exception as exc:  # capacity / rate-limit shape errors fall through
                last_exc = exc
                print(f"Attempt failed for {shape}: {exc}")
        if retry_wait:
            print(f"Waiting {retry_wait}s before retry...")
            time.sleep(retry_wait)
    raise RuntimeError(f"All launch attempts failed: {last_exc}")


def main() -> None:
    cfg = from_file()
    compartment = cfg["tenancy"]
    compute = oci.core.ComputeClient(cfg)
    vnet = oci.core.VirtualNetworkClient(cfg)
    identity = oci.identity.IdentityClient(cfg)

    ad = identity.list_availability_domains(compartment_id=compartment).data[0].name
    print("AD:", ad)

    vcn, subnet = ensure_network(vnet, compartment)
    print("VCN:", vcn.id)
    print("Subnet:", subnet.id)

    inst, shape = launch(compute, compartment, ad, subnet.id)
    print("Instance RUNNING:", inst.id, shape)

    vnics = compute.list_vnic_attachments(
        compartment_id=compartment, instance_id=inst.id
    ).data
    public_ip = None
    for attachment in vnics:
        vnic = vnet.get_vnic(attachment.vnic_id).data
        if vnic.public_ip:
            public_ip = vnic.public_ip
            break

    state = {
        "instance_id": inst.id,
        "shape": shape,
        "availability_domain": ad,
        "vcn_id": vcn.id,
        "subnet_id": subnet.id,
        "public_ip": public_ip,
        "url": f"http://{public_ip}/" if public_ip else None,
    }
    STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    STATE_PATH.write_text(json.dumps(state, indent=2), encoding="utf-8")
    print(json.dumps(state, indent=2))
    if not public_ip:
        raise SystemExit("Instance created but no public IP found")


if __name__ == "__main__":
    main()
