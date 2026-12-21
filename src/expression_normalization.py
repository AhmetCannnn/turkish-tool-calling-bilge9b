import ast

def normalize_expression(expression):

    tree = ast.parse(expression.strip(), mode="eval")

    def normalize(node):

        if isinstance(node, ast.Expression):
            return normalize(node.body)

        if isinstance(node, ast.Constant):
            if type(node.value) not in (int, float):
                raise ValueError("Unsupported constant")

            return ("number", node.value)

        if isinstance(node, ast.UnaryOp):

            if not isinstance(node.op, (ast.UAdd, ast.USub)):
                raise ValueError("Unsupported unary operator")

            return (
                type(node.op).__name__,
                normalize(node.operand)
            )

        if isinstance(node, ast.BinOp):

            if not isinstance(
                node.op,
                (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow)
            ):
                raise ValueError("Unsupported operator")

            left = normalize(node.left)
            right = normalize(node.right)

            operator = type(node.op).__name__

            # Toplama ve çarpmanın değişme özelliği
            if isinstance(node.op, (ast.Add, ast.Mult)):
                left, right = sorted(
                    [left, right],
                    key=repr
                )

            return (operator, left, right)

        raise ValueError("Unsupported expression")

    return normalize(tree)


def expressions_equivalent(first, second):

    try:
        return (
            normalize_expression(first)
            == normalize_expression(second)
        )

    except (SyntaxError, ValueError, TypeError, RecursionError):
        return False
