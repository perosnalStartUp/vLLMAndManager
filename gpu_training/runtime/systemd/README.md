# Training Worker Host Unit

`personal-lora-training-worker.service` is installed by the Training AMI build at:

```text
/etc/systemd/system/personal-lora-training-worker.service
```

The AMI/boot process must provide:

- Docker plus the NVIDIA Container Toolkit;
- the Amazon ECR credential helper configured for the instance role;
- IMDSv2-only metadata with response hop limit 2;
- `/var/lib/personal-lora-training/workspace` and `model-cache`, writable by container UID/GID
  `10001`;
- `/etc/personal-lora-training/image.env`, containing one immutable
  `TRAINING_IMAGE_REFERENCE=<repository>@sha256:<digest>`;
- `/run/personal-lora-training/runtime.env`, containing the deployment-specific `TRAINING_*`
  values listed in the worker README and mode `0600`.

The runtime file contains identifiers, ARNs and operational bounds, but no AWS key or callback
bearer value. The worker uses the instance profile and retrieves the bearer value from the
configured Secrets Manager ARN.

The unit performs an immutable image pull and a real GPU runtime preflight before starting the
long-running worker. A rollout must wait for the current worker to have no protected active job;
do not restart the service merely to force a protected instance onto a new image.

After provisioning the files:

```text
systemctl daemon-reload
systemctl enable --now personal-lora-training-worker.service
systemctl status personal-lora-training-worker.service
docker inspect --format '{{json .State.Health}}' personal-lora-training-worker
```

These commands are host operations through SSM. The repository has not executed them and contains
no AMI ID, ECR digest or AWS deployment result.
