# One-time AWS setup

Things that live in the AWS account rather than in this repo. Two groups: what the project
needs before it can run, and the extra permissions, notifications and schedule for drift monitoring.

Replace `225635015471` with your account ID, and the region and names if you changed them in
`deploy/config.toml`. Run the admin commands as an admin user, for example in AWS CloudShell
(a terminal inside the web console, which runs with the signed-in user's permissions). A normal
dev user cannot create roles, which is the point: it cannot grant itself new permissions.

Check what exists (read-only): `python -m deploy.preflight`

## 1. Needed to run the pipeline and endpoint

Created by hand once:

- S3 bucket `insurance-pricing-engine-<account-id>-us-east-2`, with the raw file at
  `data/raw/freMTPL2/freMTPL2freq.csv`
- A SageMaker execution role. Set `role_name` and `role_path` in `deploy/config.toml`
  (roles SageMaker creates sit under `service-role/`; the path is part of the ARN)
- A model package group named `InsuranceFrequencyModels`
- An IAM user for the laptop with permission to use SageMaker, ECR and S3

## 2. Drift monitoring: scheduler role and permissions (admin, once)

Replace `<EXECUTION-ROLE-NAME>` with your SageMaker execution role and `<LAPTOP-USER>` with
your dev IAM user.

```bash
cat > trust.json <<'EOF'
{"Version":"2012-10-17","Statement":[{"Effect":"Allow","Principal":{"Service":"scheduler.amazonaws.com"},"Action":"sts:AssumeRole"}]}
EOF
cat > perms.json <<'EOF'
{"Version":"2012-10-17","Statement":[
{"Effect":"Allow","Action":"sagemaker:CreateProcessingJob","Resource":"arn:aws:sagemaker:us-east-2:225635015471:processing-job/*"},
{"Effect":"Allow","Action":"iam:PassRole","Resource":"arn:aws:iam::225635015471:role/service-role/<EXECUTION-ROLE-NAME>","Condition":{"StringEquals":{"iam:PassedToService":"sagemaker.amazonaws.com"}}}]}
EOF
cat > user.json <<'EOF'
{"Version":"2012-10-17","Statement":[
{"Effect":"Allow","Action":["scheduler:CreateSchedule","scheduler:UpdateSchedule","scheduler:GetSchedule","scheduler:DeleteSchedule"],"Resource":"arn:aws:scheduler:us-east-2:225635015471:schedule/default/insurance-drift-check-weekly"},
{"Effect":"Allow","Action":"iam:PassRole","Resource":"arn:aws:iam::225635015471:role/insurance-drift-scheduler-role","Condition":{"StringEquals":{"iam:PassedToService":"scheduler.amazonaws.com"}}},
{"Effect":"Allow","Action":"iam:GetRole","Resource":"arn:aws:iam::225635015471:role/insurance-drift-scheduler-role"}]}
EOF
aws iam create-role --role-name insurance-drift-scheduler-role --assume-role-policy-document file://trust.json
aws iam put-role-policy --role-name insurance-drift-scheduler-role --policy-name start-drift-check --policy-document file://perms.json
aws iam put-user-policy --user-name <LAPTOP-USER> --policy-name drift-schedule --policy-document file://user.json
```

## 3. Drift monitoring: email alert (admin, once)

An ALERT fails the drift job on purpose. A rule watches for failed jobs named `drift-...`
and sends them to an SNS topic that emails you.

```bash
EMAIL="you@example.com"
REGION=us-east-2
TOPIC_ARN=$(aws sns create-topic --name insurance-drift-alerts --region $REGION --query TopicArn --output text)
aws sns subscribe --topic-arn $TOPIC_ARN --protocol email --notification-endpoint "$EMAIL" --region $REGION
cat > sns-policy.json <<EOF
{"Version":"2012-10-17","Statement":[{"Effect":"Allow","Principal":{"Service":"events.amazonaws.com"},"Action":"sns:Publish","Resource":"$TOPIC_ARN"}]}
EOF
aws sns set-topic-attributes --topic-arn $TOPIC_ARN --attribute-name Policy --attribute-value file://sns-policy.json --region $REGION
cat > pattern.json <<'EOF'
{"source":["aws.sagemaker"],"detail-type":["SageMaker Processing Job State Change"],"detail":{"ProcessingJobStatus":["Failed"],"ProcessingJobName":[{"prefix":"drift-"}]}}
EOF
aws events put-rule --name insurance-drift-job-failed --event-pattern file://pattern.json --region $REGION
aws events put-targets --rule insurance-drift-job-failed --region $REGION --targets "Id=1,Arn=$TOPIC_ARN"
```

Then open the email AWS sends and confirm the subscription. Check that the rule really has a
target (`aws events list-targets-by-rule --rule insurance-drift-job-failed`): an empty
`Targets` list means alerts go nowhere.

## 4. Create the schedule (laptop)

```powershell
python -m deploy.schedule create          # weekly, Monday 09:00 Central
```

Run it again after approving a new model version, so the schedule compares against the new
model's training data.
