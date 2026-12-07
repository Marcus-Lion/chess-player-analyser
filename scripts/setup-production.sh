#!/usr/bin/env bash
# Run once from an authenticated Google Cloud Shell as a project administrator.
# Uses the existing Cloud Run service and its existing build and runtime identities.
set -euo pipefail
project=chess-player-502601
number=859165106671
pool=chess-prod-github
provider=github-main
sa=chess-prod-deployer
account="$sa@$project.iam.gserviceaccount.com"
gc() { gcloud --project="$project" "$@"; }
wif() { gc iam workload-identity-pools "$@" --location=global; }
[[ "$(gc projects describe "$project" --format='value(projectNumber)')" == "$number" ]] || exit 1
runtime=$(gc run services describe chess-player-analyser --region=us-central1 --format='value(spec.template.spec.serviceAccountName)')
runtime=${runtime:-$number-compute@developer.gserviceaccount.com}
gc services enable iamcredentials.googleapis.com sts.googleapis.com
if ! wif describe "$pool" >/dev/null 2>&1; then
  wif create "$pool" --display-name="Chess production GitHub"
fi
# Never share the impersonation pool with another identity provider.
others=$(wif providers list --workload-identity-pool="$pool" --format='value(name)' | sed "\\|/providers/$provider$|d")
[[ -z "$others" ]] || { echo "Unexpected providers in $pool. Stopping." >&2; exit 1; }
condition="assertion.repository_owner_id == '121073408' && assertion.repository_id == '1290616669' && assertion.ref == 'refs/heads/main' && assertion.environment == 'production' && assertion.workflow_ref == 'Marcus-Lion/chess-player-analyser/.github/workflows/cloud-run.yml@refs/heads/main' && assertion.event_name in ['push', 'workflow_dispatch']"
action=create-oidc
if wif providers describe "$provider" --workload-identity-pool="$pool" >/dev/null 2>&1; then
  action=update-oidc
fi
wif providers "$action" "$provider" --workload-identity-pool="$pool" \
  --issuer-uri=https://token.actions.githubusercontent.com \
  --attribute-mapping="google.subject=assertion.sub,attribute.repository_id=assertion.repository_id" \
  --attribute-condition="$condition"
if ! gc iam service-accounts describe "$account" >/dev/null 2>&1; then
  gc iam service-accounts create "$sa" --display-name="Chess production deployer"
fi
for role in roles/run.sourceDeveloper roles/serviceusage.serviceUsageConsumer; do
  gc projects add-iam-policy-binding "$project" --member="serviceAccount:$account" --role="$role" --condition=None --quiet >/dev/null
done
gc iam service-accounts add-iam-policy-binding "$runtime" \
  --member="serviceAccount:$account" --role=roles/iam.serviceAccountUser --condition=None >/dev/null
gc iam service-accounts add-iam-policy-binding "$account" \
  --member="principalSet://iam.googleapis.com/projects/$number/locations/global/workloadIdentityPools/$pool/attribute.repository_id/1290616669" \
  --role=roles/iam.workloadIdentityUser --condition=None >/dev/null
echo "Production federation configured. Run the main workflow after IAM changes propagate."
