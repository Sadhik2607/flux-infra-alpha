data "aws_availability_zones" "available" {
  count = var.enabled ? 1 : 0
  state = "available"
  filter {
    name   = "opt-in-status"
    values = ["opt-in-not-required"]
  }
}

locals {
  azs = var.enabled ? sort(data.aws_availability_zones.available[0].names) : []
  subnets = var.enabled ? {
    a = { az = local.azs[0], public = "10.80.0.0/24", private = "10.80.16.0/20" }
    b = { az = local.azs[1], public = "10.80.1.0/24", private = "10.80.32.0/20" }
  } : {}
  tags = {
    Project   = var.name
    Purpose   = "inference-benchmark"
    Lifecycle = "disposable-lab"
    ManagedBy = "terraform"
  }
}

resource "aws_vpc" "lab" {
  count                = var.enabled ? 1 : 0
  cidr_block           = "10.80.0.0/16"
  enable_dns_support   = true
  enable_dns_hostnames = true
  tags                 = { Name = var.name }
}

resource "aws_subnet" "public" {
  for_each          = local.subnets
  vpc_id            = aws_vpc.lab[0].id
  cidr_block        = each.value.public
  availability_zone = each.value.az
  tags              = { Name = "${var.name}-nat-${each.key}" }
}

resource "aws_subnet" "private" {
  for_each          = local.subnets
  vpc_id            = aws_vpc.lab[0].id
  cidr_block        = each.value.private
  availability_zone = each.value.az
  tags              = { Name = "${var.name}-nodes-${each.key}" }
}

resource "aws_internet_gateway" "lab" {
  count  = var.enabled ? 1 : 0
  vpc_id = aws_vpc.lab[0].id
}

resource "aws_eip" "nat" {
  count  = var.enabled ? 1 : 0
  domain = "vpc"
}

resource "aws_nat_gateway" "lab" {
  count         = var.enabled ? 1 : 0
  subnet_id     = aws_subnet.public["a"].id
  allocation_id = aws_eip.nat[0].id
  depends_on    = [aws_internet_gateway.lab]
}

resource "aws_route_table" "public" {
  count  = var.enabled ? 1 : 0
  vpc_id = aws_vpc.lab[0].id
  route {
    cidr_block = "0.0.0.0/0"
    gateway_id = aws_internet_gateway.lab[0].id
  }
}

resource "aws_route_table" "private" {
  count  = var.enabled ? 1 : 0
  vpc_id = aws_vpc.lab[0].id
  route {
    cidr_block     = "0.0.0.0/0"
    nat_gateway_id = aws_nat_gateway.lab[0].id
  }
}

resource "aws_route_table_association" "public" {
  for_each       = aws_subnet.public
  subnet_id      = each.value.id
  route_table_id = aws_route_table.public[0].id
}

resource "aws_route_table_association" "private" {
  for_each       = aws_subnet.private
  subnet_id      = each.value.id
  route_table_id = aws_route_table.private[0].id
}
