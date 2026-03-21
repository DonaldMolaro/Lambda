"""
Lambda Cloud API Client
=======================
Base URL: https://cloud.lambda.ai/api/v1
Docs:     https://cloud.lambda.ai/api/v1/docs

Authentication
--------------
HTTP Basic Auth: API key as username, empty password.

    curl -u "$LAMBDA_API_KEY:" https://cloud.lambda.ai/api/v1/instances

Or as a Bearer token header:

    Authorization: Bearer <api_key>

All methods raise LambdaAPIError on non-2xx responses.
"""

import os
import json
from typing import Optional
import urllib.request
import urllib.error
import base64


BASE_URL = "https://cloud.lambda.ai/api/v1"


class LambdaAPIError(Exception):
    def __init__(self, status_code: int, body: dict, reason: str | None = None):
        self.status_code = status_code
        self.body = body
        self.reason = reason
        error = body.get("error", {})
        code = error.get("code")
        message = error.get("message")
        if code or message:
            detail = f"{code} — {message}"
        elif reason:
            detail = reason
        else:
            detail = "unknown error"
        super().__init__(f"HTTP {status_code}: {detail}")


class LambdaCloudClient:
    """
    Minimal client for the Lambda Cloud REST API.

    Usage:
        client = LambdaCloudClient(api_key="your-key")
        types = client.list_instance_types()
        instances = client.list_instances()
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        *,
        timeout_seconds: float = 10.0,
        user_agent: Optional[str] = None,
    ):
        if api_key is None:
            api_key = os.environ.get("LAMBDA_API_KEY")
        if not api_key:
            raise ValueError("LAMBDA_API_KEY is not set")
        self.api_key = api_key
        self.timeout_seconds = timeout_seconds
        self.user_agent = user_agent or "curl/7.79.1"
        # Basic auth: base64("api_key:")
        credentials = base64.b64encode(f"{self.api_key}:".encode()).decode()
        self._auth_header = f"Basic {credentials}"

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _request(self, method: str, path: str, body: Optional[dict] = None) -> dict:
        url = f"{BASE_URL}{path}"
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(
            url,
            data=data,
            method=method,
            headers={
                "Authorization": self._auth_header,
                "Content-Type": "application/json",
                "Accept": "application/json",
                "User-Agent": self.user_agent,
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
                raw = resp.read()
                return json.loads(raw) if raw else {}
        except urllib.error.HTTPError as exc:
            raw = exc.read()
            try:
                body_json = json.loads(raw)
            except Exception:
                body_json = {"error": {"code": "unknown", "message": raw.decode(errors="replace")}}
            raise LambdaAPIError(exc.code, body_json, reason=exc.reason) from exc
        except urllib.error.URLError as exc:
            body_json = {"error": {"code": "network_error", "message": str(exc.reason)}}
            raise LambdaAPIError(0, body_json, reason=str(exc.reason)) from exc

    # ------------------------------------------------------------------
    # Instance Types
    # ------------------------------------------------------------------

    def list_instance_types(self) -> dict:
        """
        GET /instance-types

        Returns a dict keyed by instance type name. Each value contains:
          instance_type:
            name                  str   e.g. "gpu_1x_a10"
            price_cents_per_hour  int   e.g. 60
            description           str   e.g. "1x A10 (24 GB PCIe)"
            specs:
              vcpus       int
              memory_gib  int
              storage_gib int
          regions_with_capacity_available:
            list of { name: str, description: str }

        Example response (abbreviated):
        {
          "data": {
            "gpu_1x_a10": {
              "instance_type": {
                "name": "gpu_1x_a10",
                "price_cents_per_hour": 60,
                "description": "1x A10 (24 GB PCIe)",
                "specs": {"vcpus": 30, "memory_gib": 200, "storage_gib": 1400}
              },
              "regions_with_capacity_available": [
                {"name": "us-west-1", "description": "California, USA"}
              ]
            }
          }
        }
        """
        return self._request("GET", "/instance-types")

    # ------------------------------------------------------------------
    # Instances
    # ------------------------------------------------------------------

    def list_instances(self) -> dict:
        """
        GET /instances

        Returns all running instances for the authenticated account.

        Each instance object contains:
          id              str   Unique instance identifier
          name            str   Human-readable label (may be null)
          ip              str   Public IP address (may be null while booting)
          status          str   "booting" | "active" | "unhealthy" | "terminating"
          instance_type   obj   Same schema as list_instance_types entries
          region          obj   { name, description }
          ssh_key_names   list  SSH key names attached
          file_system_names list Filesystems attached
          hostname        str   (may be null)
          jupyter_token   str   (may be null)
          jupyter_url     str   (may be null)
        """
        return self._request("GET", "/instances")

    def get_instance(self, instance_id: str) -> dict:
        """
        GET /instances/{id}

        Returns details for a single instance. Same schema as list_instances entries.
        """
        return self._request("GET", f"/instances/{instance_id}")

    # ------------------------------------------------------------------
    # Instance Operations
    # ------------------------------------------------------------------

    def launch_instance(
        self,
        region_name: str,
        instance_type_name: str,
        ssh_key_names: list[str],
        *,
        file_system_names: Optional[list[str]] = None,
        quantity: int = 1,
        name: Optional[str] = None,
        user_data: Optional[str] = None,
    ) -> dict:
        """
        POST /instance-operations/launch

        Launch one or more GPU instances.

        Required:
          region_name         str   e.g. "us-west-1"
          instance_type_name  str   e.g. "gpu_1x_h100_sxm5"
          ssh_key_names       list  At least one SSH key name from your account

        Optional:
          file_system_names   list  Persistent filesystems to attach (same region required)
          quantity            int   Number of instances to launch (default 1)
          name                str   Human-readable label
          user_data           str   cloud-init configuration (YAML string)

        Returns:
          { "data": { "instance_ids": ["<id1>", ...] } }
        """
        payload: dict = {
            "region_name": region_name,
            "instance_type_name": instance_type_name,
            "ssh_key_names": ssh_key_names,
            "quantity": quantity,
        }
        if file_system_names is not None:
            payload["file_system_names"] = file_system_names
        if name is not None:
            payload["name"] = name
        if user_data is not None:
            payload["user_data"] = user_data
        return self._request("POST", "/instance-operations/launch", payload)

    def terminate_instances(self, instance_ids: list[str]) -> dict:
        """
        POST /instance-operations/terminate

        Terminate one or more instances immediately. Billing stops after termination.

        WARNING: This is irreversible. All data on the instance (outside of attached
        filesystems) will be lost.

        Returns:
          { "data": { "terminated_instances": [ <instance objects> ] } }
        """
        return self._request(
            "POST",
            "/instance-operations/terminate",
            {"instance_ids": instance_ids},
        )

    def restart_instances(self, instance_ids: list[str]) -> dict:
        """
        POST /instance-operations/restart

        Restart one or more instances. The instance will briefly go offline.

        Returns:
          { "data": { "restarted_instances": [ <instance objects> ] } }
        """
        return self._request(
            "POST",
            "/instance-operations/restart",
            {"instance_ids": instance_ids},
        )

    # ------------------------------------------------------------------
    # SSH Keys
    # ------------------------------------------------------------------

    def list_ssh_keys(self) -> dict:
        """
        GET /ssh-keys

        Returns all SSH keys in your account.

        Each key object contains:
          id          str   Unique key identifier
          name        str   Human-readable label
          public_key  str   The public key string
        """
        return self._request("GET", "/ssh-keys")

    def add_ssh_key(self, name: str, public_key: str) -> dict:
        """
        POST /ssh-keys

        Add an existing SSH public key to your account.

        Accepted formats: OpenSSH (default from ssh-keygen), RFC4716 (PuTTYgen).

        Returns the created key object:
          { "data": { "id": str, "name": str, "public_key": str } }
        """
        return self._request("POST", "/ssh-keys", {"name": name, "public_key": public_key})

    def delete_ssh_key(self, ssh_key_id: str) -> dict:
        """
        DELETE /ssh-keys/{id}

        Delete an SSH key from your account. The key must not be the only key
        attached to a running instance.
        """
        return self._request("DELETE", f"/ssh-keys/{ssh_key_id}")

    # ------------------------------------------------------------------
    # Filesystems
    # ------------------------------------------------------------------

    def list_filesystems(self) -> dict:
        """
        GET /file-systems

        Returns all persistent filesystems in your account.

        Each filesystem object contains:
          id          str   Unique filesystem identifier
          name        str   Human-readable label
          created     str   ISO-8601 creation timestamp
          mount_point str   Path where the filesystem is mounted on instances
          region      obj   { name, description }
          is_in_use   bool  Whether it is currently attached to a running instance
          bytes_used  int   Current usage in bytes
        """
        return self._request("GET", "/file-systems")

    # ------------------------------------------------------------------
    # Images (alternative base images for instances)
    # ------------------------------------------------------------------

    def list_images(self) -> dict:
        """
        GET /images

        Returns all available base images that can be used when launching instances.

        Each image object contains:
          id           str   Unique image identifier
          created      str   ISO-8601 creation timestamp
          description  str   Human-readable description
          name         str   Image name
        """
        return self._request("GET", "/images")
