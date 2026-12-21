output "deploy_role_arn" {
  description = "Assumed by the deploy workflow. Publish as a repo variable, not a secret - it is not one."
  value       = aws_iam_role.deploy.arn
}

output "provider_arn" {
  value = local.provider_arn
}

output "notify_role_arn" {
  description = "Assumed by a failed collector or watchdog run. Publish as the repo variable AWS_NOTIFY_ROLE_ARN."
  value       = one(aws_iam_role.notify[*].arn)
}
