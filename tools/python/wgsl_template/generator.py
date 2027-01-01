# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
"""PASS2: pattern matching, directives, and code generation.

The state machine in :func:`_generate_impl` tracks parentheses,
brackets, a function-call stack, the ``$MAIN`` context, and a separate
output bucket for ``#if``/``#elif`` condition expressions. ``#if``
expressions go through the same pattern matcher as the body but their
output is buffered and flushed between ``if (`` and ``) {\n``.
"""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass, field

from .code_generator.static_cpp import (
    CodeSegment,
    CodeSegmentArg,
    StaticCodeGenerator,
)
from .code_pattern import (
    DEFAULT_PATTERNS,
    CodePattern,
    create_param_pattern,
    lookup_pattern,
)
from .errors import WgslTemplateGenerateError
from .types import (
    GenerateResult,
    ParsedLine,
    TemplatePass1,
    TemplatePass2,
    TemplateRepository,
)

# ----------------------------------------------------------------------
# Generator state
# ----------------------------------------------------------------------


@dataclass
class _FunctionCallState:
    name: str
    parentheses_state: int
    params: list[list[CodeSegment]] = field(default_factory=list)
    current_param: list[CodeSegment] = field(default_factory=list)
    caller: str | None = None
    arg_types: list[str] = field(default_factory=list)


@dataclass
class _LoopState:
    pattern: CodePattern
    bracket_depth: int
    if_depth: int
    line_number: int


# preprocessIfStack entry: (type, init_paren, init_bracket, prev_paren, prev_bracket)
_IfStackEntry = list[object]

# Open WGSL blocks ("template" marks a template loop body) and the breakable keyword awaiting its "{".
_BlockState = tuple[tuple[str, ...], str | None]


@dataclass
class _GeneratorState:
    repo: TemplateRepository
    pass1: list[ParsedLine]
    code_generator: StaticCodeGenerator
    file_path: str

    current_line: int = 0
    current_column: int = 0
    preprocess_if_stack: list[_IfStackEntry] = field(default_factory=list)
    patterns: list[CodePattern] = field(default_factory=lambda: list(DEFAULT_PATTERNS))
    current_function_call: list[_FunctionCallState] = field(default_factory=list)
    current_parentheses_state: int = 0
    main_function: str = "not-started"  # "not-started" | "started" | "ended"
    current_bracket_state: int = 0
    result: list[CodeSegment] = field(default_factory=list)
    used_params: dict[str, str] = field(default_factory=dict)  # name -> param-type
    used_variables: dict[str, str] = field(default_factory=dict)  # name -> variable-type
    loops: list[_LoopState] = field(default_factory=list)
    loop_count: int = 0
    array_read_count: int = 0

    def use_variable(self, name: str, pattern: CodePattern) -> None:
        # A storage operation in any branch requires the derived helper, regardless of use order.
        if self.used_variables.get(name) != "shader-variable":
            self.used_variables[name] = pattern.variable_type


# ----------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------


def _merge_adjacent_segments(segments: list[CodeSegment]) -> list[CodeSegment]:
    """Merge runs of adjacent ``raw`` or ``code`` segments to keep the
    final ``emit`` output compact."""
    out: list[CodeSegment] = []
    for seg in segments:
        if out and out[-1].type == seg.type and seg.type in ("raw", "code"):
            out[-1].content += seg.content
        else:
            out.append(CodeSegment(type=seg.type, content=seg.content))
    return out


def _match_next_pattern(
    content: str, patterns: list[CodePattern]
) -> tuple[CodePattern, int, int, re.Match[str] | None] | None:
    """Find the pattern that starts earliest in ``content``.

    Returns ``(pattern, start_index, length, match)`` or ``None``.
    """
    earliest: tuple[CodePattern, int, int, re.Match] | None = None
    for pattern in patterns:
        regex = pattern.pattern
        if isinstance(regex, str):
            regex = re.compile(regex)
        m = regex.search(content)
        if m is None:
            continue
        idx = m.start()
        if earliest is None or idx < earliest[1]:
            earliest = (pattern, idx, len(m.group(0)), m)
    return earliest


# ----------------------------------------------------------------------
# Core generator
# ----------------------------------------------------------------------


def _generate_impl(state: _GeneratorState, preserve_code_reference: bool) -> None:
    pass1 = state.pass1
    cg = state.code_generator
    if_stack = state.preprocess_if_stack
    patterns = state.patterns
    fn_call = state.current_function_call

    # current_pre_processor_expression:
    #   None  - normal output flow
    #   list  - buffering segments for an #if/#elif condition
    pre_processor_expression: list[CodeSegment] | None = None
    parsing_loop_bound = False
    # Keep all possible branch endings until the next shader token resolves them.
    selector_context = {False}
    selector_stack: list[tuple[set[bool], set[bool]]] = []
    declaration_context = {"none"}
    declaration_stack: list[tuple[set[str], set[str]]] = []
    square_bracket_context = {0}
    square_bracket_stack: list[tuple[set[int], set[int]]] = []
    block_context: set[_BlockState] = {((), None)}
    block_stack: list[tuple[set[_BlockState], set[_BlockState]]] = []

    def output(typ: str, content: str) -> None:
        nonlocal pre_processor_expression, selector_context
        seg = CodeSegment(type=typ, content=content)
        if pre_processor_expression is not None:
            if typ == "raw":
                raise WgslTemplateGenerateError(
                    f"Raw content inside preprocessor expression at line "
                    f"{state.current_line + 1}, column {state.current_column}",
                    "code-generation-failed",
                    file_path=state.file_path,
                    line_number=state.current_line + 1,
                )
            elif typ == "code" and content == "\n":
                # End of expression — newline closes the #if line.
                pass
            else:
                if not parsing_loop_bound:
                    seg.type = "raw"  # convert to raw inside the expression
                pre_processor_expression.append(seg)
            return

        if typ == "code" and content.strip():
            selector_context = {content.rstrip().endswith(".")}
        elif typ == "expression":
            selector_context = {False}

        if fn_call:
            if typ == "raw":
                raise WgslTemplateGenerateError(
                    f"Raw content inside function call at line {state.current_line + 1}, column {state.current_column}",
                    "code-generation-failed",
                    file_path=state.file_path,
                    line_number=state.current_line + 1,
                )
            fn_call[-1].current_param.append(seg)
        else:
            state.result.append(seg)

    def emit_integer(value: str) -> None:
        # Separate negative literals from adjacent WGSL operators. Helpers render their own arguments.
        if fn_call or pre_processor_expression is not None:
            output("expression", value)
        else:
            output("code", "(")
            output("expression", value)
            output("code", ")")

    def read_array(name: str, line: str) -> None:
        if pre_processor_expression is not None:
            raise loop_error(f"Template array {name} cannot be used in a directive or loop bound")
        if len(selector_context) > 1:
            raise loop_error(f"Ambiguous member selector for template array {name}")
        if selector_context == {True}:
            output("code", name)
            return

        match = re.match(r"\s*\[\s*([+-]?[0-9]+|[a-zA-Z_][a-zA-Z0-9_]*)\s*\]", line[state.current_column :])
        if not match:
            raise loop_error(f"Expected {name}[integer literal or template loop index]")
        state.current_column += match.end()
        token = match[1]
        if token.isidentifier():
            loop = next((loop for loop in state.loops if loop.pattern.pattern.fullmatch(token)), None)
            if loop is None:
                raise loop_error(f"Template array {name} index '{token}' is not an active template loop index")
            index = str(loop.pattern.replace)
        else:
            try:
                literal = int(token)
            except ValueError:
                raise loop_error(f"Template array {name} index must fit in int32") from None
            if not -(2**31) <= literal < 2**31:
                raise loop_error(f"Template array {name} index must fit in int32")
            index = str(literal)

        state.used_params[name] = "int[]"
        result = f"__array_{state.array_read_count}"
        state.array_read_count += 1
        # Check at the point of use, before emitting any enclosing helper call.
        state.result.append(CodeSegment("raw", cg.array_read(name, index, result)))
        emit_integer(result)

    def process_pattern_match(line: str, restline: str, next_match) -> None:
        """Handle one pattern match. Mutates state in place."""
        nonlocal pre_processor_expression, square_bracket_context
        pattern, start_idx, length, match = next_match

        matched = line[state.current_column + start_idx : state.current_column + start_idx + length]

        # Advance past the matched text.
        state.current_column += start_idx + length

        caller: str | None = None

        ptype = pattern.type
        if parsing_loop_bound and ptype in ("function", "method", "variable", "loop"):
            raise loop_error("Loop bounds require integer values, not shader helpers")

        if ptype == "control":
            if matched == "(":
                state.current_parentheses_state += 1
                output("code", "(")
            elif matched in ("[", "]"):
                if pre_processor_expression is None:
                    delta = 1 if matched == "[" else -1
                    square_bracket_context = {depth + delta for depth in square_bracket_context}
                    if state.loops and min(square_bracket_context) < 0:
                        raise loop_error("Unbalanced square brackets in loop body")
                output("code", matched)
            elif matched == ",":
                if fn_call and fn_call[-1].parentheses_state + 1 == state.current_parentheses_state:
                    call = fn_call[-1]
                    if not call.current_param:
                        raise WgslTemplateGenerateError(
                            f"Empty parameter at line {state.current_line + 1}, column {state.current_column}",
                            "parameter-missing",
                            file_path=state.file_path,
                            line_number=state.current_line + 1,
                        )
                    call.params.append(call.current_param)
                    call.current_param = []
                else:
                    output("code", ",")
            elif matched == ")":
                state.current_parentheses_state -= 1
                if state.current_parentheses_state < 0:
                    raise WgslTemplateGenerateError(
                        f"Unmatched closing parenthesis at line "
                        f"{state.current_line + 1}, column "
                        f"{state.current_column}",
                        "code-generation-failed",
                        file_path=state.file_path,
                        line_number=state.current_line + 1,
                    )
                if fn_call and fn_call[-1].parentheses_state == state.current_parentheses_state:
                    call = fn_call.pop()
                    if call.current_param:
                        call.params.append(call.current_param)
                    params = [_merge_adjacent_segments(p) for p in call.params]
                    # Trim leading/trailing whitespace-only or whitespace
                    # text from each parameter.
                    for param in params:
                        if param and param[-1].type == "code":
                            if param[-1].content.strip() == "":
                                param.pop()
                            else:
                                param[-1].content = param[-1].content.rstrip()
                        if param and param[0].type == "code":
                            if param[0].content.strip() == "":
                                param.pop(0)
                            else:
                                param[0].content = param[0].content.lstrip()

                    code_args = [
                        CodeSegmentArg(
                            type=(call.arg_types[i] if i < len(call.arg_types) else "auto"),
                            code=p,
                        )
                        for i, p in enumerate(params)
                    ]

                    if call.caller:
                        emitted = cg.method(call.caller, call.name, code_args)
                    else:
                        emitted = cg.function(call.name, code_args)
                    output("expression", emitted)
                else:
                    output("code", ")")
            elif matched == "{":
                state.current_bracket_state += 1
                output("code", "{")
            elif matched == "}":
                if state.loops and state.current_bracket_state == state.loops[-1].bracket_depth:
                    loop = state.loops[-1]
                    if len(if_stack) != loop.if_depth:
                        raise loop_error("Conditional directive crosses loop boundary")
                    if state.current_parentheses_state or fn_call:
                        raise loop_error("Unbalanced expression in loop body")
                    if square_bracket_context != {0}:
                        raise loop_error("Square bracket expression crosses loop boundary")
                    output("raw", "}\n}\n")
                    patterns.remove(loop.pattern)
                    state.loops.pop()
                    state.current_bracket_state -= 1
                    return
                state.current_bracket_state -= 1
                if state.current_bracket_state < 0:
                    raise WgslTemplateGenerateError(
                        f"Unmatched closing bracket at line {state.current_line + 1}, column {state.current_column}",
                        "code-generation-failed",
                        file_path=state.file_path,
                        line_number=state.current_line + 1,
                    )
                if state.current_bracket_state == 0 and state.main_function == "started":
                    output("raw", "MainFunctionEnd();\n")
                    state.main_function = "ended"
                else:
                    output("code", "}")
            elif "$MAIN" in matched:
                if state.main_function != "not-started":
                    raise WgslTemplateGenerateError(
                        f"Multiple main function start ($MAIN) detected at "
                        f"line {state.current_line + 1}, column "
                        f"{state.current_column}",
                        "code-generation-failed",
                        file_path=state.file_path,
                        line_number=state.current_line + 1,
                    )
                if fn_call:
                    raise WgslTemplateGenerateError(
                        f"$MAIN directive inside function call at line "
                        f"{state.current_line + 1}, column "
                        f"{state.current_column}",
                        "code-generation-failed",
                        file_path=state.file_path,
                        line_number=state.current_line + 1,
                    )
                if state.current_parentheses_state != 0:
                    raise WgslTemplateGenerateError(
                        f"$MAIN directive inside parentheses at line "
                        f"{state.current_line + 1}, column "
                        f"{state.current_column}",
                        "code-generation-failed",
                        file_path=state.file_path,
                        line_number=state.current_line + 1,
                    )
                if state.current_bracket_state != 0:
                    raise WgslTemplateGenerateError(
                        f"$MAIN directive inside brackets at line "
                        f"{state.current_line + 1}, column "
                        f"{state.current_column}",
                        "code-generation-failed",
                        file_path=state.file_path,
                        line_number=state.current_line + 1,
                    )
                if pre_processor_expression is not None:
                    raise WgslTemplateGenerateError(
                        f"$MAIN directive inside preprocessor expression "
                        f"at line {state.current_line + 1}, column "
                        f"{state.current_column}",
                        "code-generation-failed",
                        file_path=state.file_path,
                        line_number=state.current_line + 1,
                    )
                state.main_function = "started"
                output("raw", "MainFunctionStart();\n")
                state.current_bracket_state = 1

        elif ptype == "loop-index":
            receiver_match = _match_next_pattern(
                line[state.current_column - length :],
                [p for p in patterns if p.type in ("method", "property", "variable")],
            )
            if receiver_match is not None and receiver_match[1] == 0:
                raise loop_error("Loop index conflicts with a shader variable used in its body")
            if not parsing_loop_bound and pre_processor_expression is None and len(selector_context) > 1:
                raise loop_error("Loop index has inconsistent member-selector context across conditional branches")
            if not parsing_loop_bound and pre_processor_expression is None and selector_context == {True}:
                output("code", matched)
                return
            emit_integer(str(pattern.replace))
        elif ptype == "loop":
            raise loop_error("loop(...) must have a standalone header followed by an opening brace")
        elif ptype == "param":
            if pattern.param_type == "int[]":
                read_array(matched, line)
                return
            state.used_params[matched] = pattern.param_type or "int"
            output("expression", cg.param(matched))

        elif ptype == "variable":
            variable_name = matched
            if isinstance(pattern.replace, list) and pattern.replace and pattern.replace[0]:
                variable_name = pattern.replace[0]
            state.use_variable(variable_name, pattern)
            output("expression", cg.variable(variable_name))

        elif ptype in ("method", "function"):
            # Method-call patterns first extract their receiver, then
            # fall through to the same logic as a plain function call.
            if ptype == "method":
                if isinstance(pattern.replace, list) and pattern.replace and pattern.replace[0]:
                    caller = pattern.replace[0]
                else:
                    span = match.span(1)
                    caller = restline[span[0] : span[1]]
                state.use_variable(caller, pattern)

            # Resolve function/method name.
            replace_index = 1 if caller else 0
            if (
                isinstance(pattern.replace, list)
                and len(pattern.replace) > replace_index
                and pattern.replace[replace_index]
            ):
                name = pattern.replace[replace_index]
            else:
                group_index = 2 if caller else 1
                span = match.span(group_index)
                name = restline[span[0] : span[1]]

            fn_call.append(
                _FunctionCallState(
                    name=name,
                    parentheses_state=state.current_parentheses_state,
                    caller=caller,
                    arg_types=list(pattern.arg_types) if pattern.arg_types else [],
                )
            )
            state.current_parentheses_state += 1

        elif ptype == "property":
            if isinstance(pattern.replace, list) and pattern.replace and pattern.replace[0]:
                caller = pattern.replace[0]
            else:
                span = match.span(1)
                caller = restline[span[0] : span[1]]
            state.use_variable(caller, pattern)
            if isinstance(pattern.replace, list) and len(pattern.replace) > 1 and pattern.replace[1]:
                name = pattern.replace[1]
            else:
                span = match.span(2)
                name = restline[span[0] : span[1]]
            output("expression", cg.property(caller, name))

    def check_loop_body_tokens(content: str) -> None:
        nonlocal declaration_context, block_context
        if pre_processor_expression is None:
            for token in re.findall(r"[a-zA-Z_][a-zA-Z0-9_]*|[^\s]", content):
                next_blocks = set()
                for blocks, pending in block_context:
                    if token in ("break", "continue"):
                        targets = ("for", "while", "loop") + (("switch",) if token == "break" else ())
                        target = next((b for b in reversed(blocks) if b in targets or b == "template"), None)
                        if target == "template":
                            raise loop_error("break and continue cannot exit a template loop body")
                    if token == "{":
                        next_blocks.add(((*blocks, pending or "block"), None))
                    elif token == "}":
                        next_blocks.add((blocks[:-1], None))
                    elif token in ("for", "while", "loop", "switch"):
                        next_blocks.add((blocks, token))
                    else:
                        next_blocks.add((blocks, pending))
                block_context = next_blocks
                next_context = set()
                for context in declaration_context:
                    if context == "var" and token == "<":
                        next_context.add("qualifier")
                    elif context == "qualifier":
                        next_context.add("name" if token == ">" else "qualifier")
                    else:
                        if context in ("name", "var") and any(
                            loop.pattern.pattern.fullmatch(token) for loop in state.loops
                        ):
                            raise loop_error("Cannot redeclare a template loop index")
                        next_context.add("var" if token == "var" else "name" if token in ("let", "const") else "none")
                declaration_context = next_context

    def process_current_line(line: str) -> None:
        """Tokenize and emit ``line`` from ``current_column`` onward."""
        while state.current_column < len(line):
            restline = line[state.current_column :]
            nxt = _match_next_pattern(restline, patterns)
            if nxt is None:
                break
            start_idx = nxt[1]
            check_loop_body_tokens(restline[: start_idx + nxt[2]])
            if start_idx > 0:
                prefix = line[state.current_column : state.current_column + start_idx]
                closes_template_loop = (
                    state.loops
                    and state.current_bracket_state == state.loops[-1].bracket_depth
                    and restline[start_idx : start_idx + nxt[2]] == "}"
                )
                if prefix.strip() or not closes_template_loop:
                    output("code", prefix)
            process_pattern_match(line, restline, nxt)
        if state.current_column < len(line):
            check_loop_body_tokens(line[state.current_column :])
            output("code", line[state.current_column :])
        output("code", "\n")

    def loop_error(message: str) -> WgslTemplateGenerateError:
        reference = pass1[state.current_line].code_reference
        return WgslTemplateGenerateError(
            message,
            "code-generation-failed",
            file_path=reference.file_path,
            line_number=reference.line_number,
        )

    def loop_bound(text: str) -> str:
        nonlocal pre_processor_expression, parsing_loop_bound
        if not text:
            raise loop_error("Empty loop bound")
        pre_processor_expression = []
        parsing_loop_bound = True
        state.current_column = 0
        process_current_line(text)
        segments = pre_processor_expression
        pre_processor_expression = None
        parsing_loop_bound = False
        if state.current_parentheses_state != 0 or fn_call:
            raise loop_error("Unbalanced loop bound")
        # Bounds are host integers, never shader expressions or arbitrary C++.
        atoms: dict[str, str] = {}
        expression = ""
        for segment in segments:
            if segment.type == "code" and not re.fullmatch(r"[0-9\s()+\-]*", segment.content):
                raise loop_error("Loop bounds require integer literals, parameters, indices, or metadata (+/- allowed)")
            if segment.type == "code":
                expression += segment.content
            else:
                atom = f"bound_{len(atoms)}"
                atoms[atom] = f"static_cast<int64_t>({segment.content})"
                expression += atom

        def render(node: ast.AST) -> str:
            if isinstance(node, ast.Constant) and type(node.value) is int:
                if node.value > 2147483647:
                    raise loop_error("Loop integer literals must fit in int32")
                return f"{node.value}LL"
            if isinstance(node, ast.Name) and node.id in atoms:
                return atoms[node.id]
            if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub)):
                operator = "+" if isinstance(node.op, ast.Add) else "-"
                return f"({render(node.left)} {operator} {render(node.right)})"
            if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
                if isinstance(node.op, ast.USub) and isinstance(node.operand, ast.Constant):
                    if type(node.operand.value) is int and node.operand.value == 2147483648:
                        return "(-2147483648LL)"
                operator = "+" if isinstance(node.op, ast.UAdd) else "-"
                return f"({operator}{render(node.operand)})"
            raise loop_error("Invalid integer loop bound")

        try:
            tree = ast.parse(expression.strip(), mode="eval")
        except SyntaxError:
            raise loop_error("Invalid integer loop bound") from None
        return render(tree.body)

    def start_loop(line: str) -> bool:
        nonlocal block_context
        if not any(p.type == "loop" for p in patterns) or not re.match(r"\s*loop\s*\(", line):
            return False
        if state.current_parentheses_state or fn_call:
            raise loop_error("Loop header inside an expression")
        if square_bracket_context != {0}:
            raise loop_error("Square bracket expression crosses loop boundary")
        match = re.fullmatch(r"\s*loop\s*\((.*)\)\s*\{\s*", line)
        if match is None:
            raise loop_error("Expected loop(index, begin, end[, step]) { on a standalone line")
        args = []
        depth = 0
        start = 0
        header = match.group(1)
        for pos, char in enumerate(header):
            if char == "(":
                depth += 1
            elif char == ")":
                depth -= 1
            elif char == "," and depth == 0:
                args.append(header[start:pos].strip())
                start = pos + 1
        args.append(header[start:].strip())
        if depth or len(args) not in (3, 4):
            raise loop_error("Expected loop(index, begin, end[, step])")
        name = args[0]
        if not re.fullmatch(r"[a-zA-Z_][a-zA-Z0-9_]*", name) or name == "loop":
            raise loop_error("Invalid loop index name")
        if name in state.used_variables or any(
            p.type in ("param", "loop-index") and p.pattern.fullmatch(name) for p in patterns
        ):
            raise loop_error("Loop index conflicts with a parameter, variable, or active index")
        bounds = [loop_bound(arg) for arg in args[1:]]
        if name in state.used_variables:
            raise loop_error("Loop index conflicts with a shader variable used in its bounds")
        if len(bounds) == 2:
            bounds.append("1")
        prefix = f"__loop_{state.loop_count}"
        state.loop_count += 1
        output("raw", "{\n")
        for suffix, bound in zip(("begin", "end", "step"), bounds, strict=True):
            output("raw", f"const int64_t {prefix}_{suffix} = {bound};\n")
        output("raw", f'ORT_RETURN_IF_NOT({prefix}_step > 0, "Template loop step must be positive");\n')
        # Restrict bounds to int32 so signed range differences and increments cannot overflow int64.
        for suffix in ("begin", "end", "step"):
            output(
                "raw",
                f"ORT_RETURN_IF_NOT({prefix}_{suffix} >= (-2147483647LL - 1) && "
                f'{prefix}_{suffix} <= 2147483647LL, "Template loop bound exceeds int32 range");\n',
            )
        # The body only sees values within the checked bounds, even when the final increment exceeds int32.
        output(
            "raw",
            f"for (int64_t {prefix}_counter = {prefix}_begin; "
            f"{prefix}_counter < {prefix}_end; {prefix}_counter += {prefix}_step) {{\n"
            f"[[maybe_unused]] const int {prefix}_index = static_cast<int>({prefix}_counter);\n",
        )
        pattern = CodePattern(
            type="loop-index", pattern=re.compile(rf"\b{re.escape(name)}\b"), replace=f"{prefix}_index"
        )
        patterns.insert(0, pattern)
        state.current_bracket_state += 1
        state.loops.append(_LoopState(pattern, state.current_bracket_state, len(if_stack), state.current_line + 1))
        block_context = {((*blocks, "template"), None) for blocks, _ in block_context}
        return True

    previous_line_was_empty = True

    for i in range(len(pass1)):
        line = pass1[i].line
        state.current_line = i
        state.current_column = 0

        if preserve_code_reference:
            max_line_number = len(pass1)
            line_number_width = len(str(max_line_number))
            padded_line_number = str(state.current_line + 1).rjust(line_number_width)
            source_path = pass1[i].code_reference.file_path
            source_template = state.repo.templates[source_path]
            assert isinstance(source_template, TemplatePass1)
            source_line = source_template.raw[pass1[i].code_reference.line_number - 1]
            output("raw", f"// {padded_line_number} | {source_line}".rstrip() + "\n")

        if line == "":
            if i == len(pass1) - 1:
                continue
            if previous_line_was_empty:
                continue
            previous_line_was_empty = True
        else:
            previous_line_was_empty = False

        stripped = line.lstrip()
        if start_loop(line):
            continue
        if state.loops:
            if stripped.startswith(("#elif", "#else", "#endif")) and len(if_stack) <= state.loops[-1].if_depth:
                raise loop_error("Conditional directive crosses loop boundary")
        if stripped.startswith("#"):
            if stripped.startswith("#use "):
                uses = [p for p in stripped[5:].split(" ") if p.strip()]
                for use in uses:
                    pat = lookup_pattern(use)
                    if pat is None:
                        raise WgslTemplateGenerateError(
                            f"Unknown use: {use} at line {state.current_line + 1}",
                            "code-pattern-not-found",
                            file_path=state.file_path,
                            line_number=state.current_line + 1,
                        )
                    patterns.append(pat)
            elif stripped.startswith("#param "):
                params = [p for p in stripped[7:].split(" ") if p.strip()]
                if not params:
                    raise WgslTemplateGenerateError(
                        f"No parameters specified in #param directive at line {state.current_line + 1}",
                        "parameter-missing",
                        file_path=state.file_path,
                        line_number=state.current_line + 1,
                    )
                for declaration in params:
                    param = declaration.removesuffix("[]")
                    if any(loop.pattern.pattern.fullmatch(param) for loop in state.loops):
                        raise loop_error("Parameter conflicts with an active loop index")
                    pat = create_param_pattern(param, is_array=declaration.endswith("[]"))
                    # Allow duplicates if same; error on type mismatch.
                    pat_str = pat.pattern.pattern if hasattr(pat.pattern, "pattern") else str(pat.pattern)
                    existing = next(
                        (
                            p
                            for p in patterns
                            if p.type == "param"
                            and (p.pattern.pattern if hasattr(p.pattern, "pattern") else str(p.pattern)) == pat_str
                        ),
                        None,
                    )
                    if existing is None:
                        patterns.append(pat)
                    else:
                        existing_type = existing.param_type or "int"
                        new_type = pat.param_type or "int"
                        if existing_type != new_type:
                            raise WgslTemplateGenerateError(
                                f"Duplicate param with different type: {param} at line {state.current_line + 1}",
                                "parameter-type-mismatch",
                                file_path=state.file_path,
                                line_number=state.current_line + 1,
                            )
            elif stripped.startswith("#if "):
                if fn_call:
                    raise WgslTemplateGenerateError(
                        f"Preprocessor directive inside function call at line {state.current_line + 1}",
                        "code-generation-failed",
                        file_path=state.file_path,
                        line_number=state.current_line + 1,
                    )
                condition = stripped[4:].strip()
                if not condition:
                    raise WgslTemplateGenerateError(
                        f"Empty condition in #if directive at line {state.current_line + 1}",
                        "code-generation-failed",
                        file_path=state.file_path,
                        line_number=state.current_line + 1,
                    )

                leading_ws = len(line) - len(stripped)
                state.current_column = leading_ws + 4
                selector_stack.append((selector_context.copy(), set()))
                declaration_stack.append((declaration_context.copy(), set()))
                block_stack.append((block_context.copy(), set()))
                square_bracket_stack.append((square_bracket_context.copy(), set()))
                if_stack.append(
                    [
                        "if",
                        state.current_parentheses_state,
                        state.current_bracket_state,
                        None,
                        None,
                    ]
                )
                output("raw", "if (")
                pre_processor_expression = []
                cached_paren = state.current_parentheses_state
                state.current_parentheses_state = 0
                process_current_line(line)
                if state.current_parentheses_state != 0:
                    raise WgslTemplateGenerateError(
                        f"Unmatched parentheses in preprocessor expression at line {state.current_line + 1}",
                        "code-generation-failed",
                        file_path=state.file_path,
                        line_number=state.current_line + 1,
                    )
                state.current_parentheses_state = cached_paren
                state.result.extend(pre_processor_expression)
                pre_processor_expression = None
                output("raw", ") {\n")
            elif stripped.startswith("#elif "):
                if not if_stack or if_stack[-1][0] not in ("if", "elif"):
                    raise WgslTemplateGenerateError(
                        f"#elif mismatch at line {state.current_line + 1}",
                        "code-generation-failed",
                        line_number=state.current_line + 1,
                    )
                if fn_call:
                    raise WgslTemplateGenerateError(
                        f"Preprocessor directive inside function call at line {state.current_line + 1}",
                        "code-generation-failed",
                        file_path=state.file_path,
                        line_number=state.current_line + 1,
                    )

                prev_paren = if_stack[-1][3]
                if prev_paren is not None and state.current_parentheses_state != prev_paren:
                    raise WgslTemplateGenerateError(
                        f"Parentheses state mismatch in #elif directive at "
                        f"line {state.current_line + 1}, expected "
                        f"{prev_paren}, got {state.current_parentheses_state}",
                        "code-generation-failed",
                        file_path=state.file_path,
                        line_number=state.current_line + 1,
                    )
                prev_bracket = if_stack[-1][4]
                if prev_bracket is not None and state.current_bracket_state != prev_bracket:
                    raise WgslTemplateGenerateError(
                        f"Bracket state mismatch in #elif directive at "
                        f"line {state.current_line + 1}, expected "
                        f"{prev_bracket}, got {state.current_bracket_state}",
                        "code-generation-failed",
                        file_path=state.file_path,
                        line_number=state.current_line + 1,
                    )
                if_stack[-1][3] = state.current_parentheses_state
                if_stack[-1][4] = state.current_bracket_state
                state.current_parentheses_state = if_stack[-1][1]
                state.current_bracket_state = if_stack[-1][2]
                selector_stack[-1][1].update(selector_context)
                selector_context = selector_stack[-1][0].copy()
                declaration_stack[-1][1].update(declaration_context)
                declaration_context = declaration_stack[-1][0].copy()
                block_stack[-1][1].update(block_context)
                block_context = block_stack[-1][0].copy()
                square_bracket_stack[-1][1].update(square_bracket_context)
                square_bracket_context = square_bracket_stack[-1][0].copy()

                condition = stripped[6:].strip()
                if not condition:
                    raise WgslTemplateGenerateError(
                        f"Empty condition in #elif directive at line {state.current_line + 1}",
                        "code-generation-failed",
                        file_path=state.file_path,
                        line_number=state.current_line + 1,
                    )

                leading_ws = len(line) - len(stripped)
                state.current_column = leading_ws + 6
                if_stack[-1][0] = "elif"
                output("raw", "} else if (")
                pre_processor_expression = []
                cached_paren = state.current_parentheses_state
                state.current_parentheses_state = 0
                process_current_line(line)
                if state.current_parentheses_state != 0:
                    raise WgslTemplateGenerateError(
                        f"Unmatched parentheses in preprocessor expression at line {state.current_line + 1}",
                        "code-generation-failed",
                        file_path=state.file_path,
                        line_number=state.current_line + 1,
                    )
                state.current_parentheses_state = cached_paren
                state.result.extend(pre_processor_expression)
                pre_processor_expression = None
                output("raw", ") {\n")
            elif stripped.startswith("#else"):
                if not if_stack or if_stack[-1][0] not in ("if", "elif"):
                    raise WgslTemplateGenerateError(
                        f"#else mismatch at line {state.current_line + 1}",
                        "code-generation-failed",
                        line_number=state.current_line + 1,
                    )
                if fn_call:
                    raise WgslTemplateGenerateError(
                        f"Preprocessor directive inside function call at line {state.current_line + 1}",
                        "code-generation-failed",
                        file_path=state.file_path,
                        line_number=state.current_line + 1,
                    )

                prev_paren = if_stack[-1][3]
                if prev_paren is not None and state.current_parentheses_state != prev_paren:
                    raise WgslTemplateGenerateError(
                        f"Parentheses state mismatch in #elif directive at "
                        f"line {state.current_line + 1}, expected "
                        f"{prev_paren}, got {state.current_parentheses_state}",
                        "code-generation-failed",
                        file_path=state.file_path,
                        line_number=state.current_line + 1,
                    )
                prev_bracket = if_stack[-1][4]
                if prev_bracket is not None and state.current_bracket_state != prev_bracket:
                    raise WgslTemplateGenerateError(
                        f"Bracket state mismatch in #elif directive at "
                        f"line {state.current_line + 1}, expected "
                        f"{prev_bracket}, got {state.current_bracket_state}",
                        "code-generation-failed",
                        file_path=state.file_path,
                        line_number=state.current_line + 1,
                    )
                if_stack[-1][3] = state.current_parentheses_state
                if_stack[-1][4] = state.current_bracket_state
                state.current_parentheses_state = if_stack[-1][1]
                state.current_bracket_state = if_stack[-1][2]
                selector_stack[-1][1].update(selector_context)
                selector_context = selector_stack[-1][0].copy()
                declaration_stack[-1][1].update(declaration_context)
                declaration_context = declaration_stack[-1][0].copy()
                block_stack[-1][1].update(block_context)
                block_context = block_stack[-1][0].copy()
                square_bracket_stack[-1][1].update(square_bracket_context)
                square_bracket_context = square_bracket_stack[-1][0].copy()

                if stripped[5:].strip() != "":
                    raise WgslTemplateGenerateError(
                        f"Unexpected content after #else at line {state.current_line + 1}",
                        "code-generation-failed",
                        file_path=state.file_path,
                        line_number=state.current_line + 1,
                    )
                if_stack[-1][0] = "else"
                output("raw", "} else {\n")
            elif stripped.startswith("#endif"):
                if not if_stack:
                    raise WgslTemplateGenerateError(
                        f"#endif mismatch at line {state.current_line + 1}",
                        "code-generation-failed",
                        line_number=state.current_line + 1,
                    )
                if fn_call:
                    raise WgslTemplateGenerateError(
                        f"Preprocessor directive inside function call at line {state.current_line + 1}",
                        "code-generation-failed",
                        file_path=state.file_path,
                        line_number=state.current_line + 1,
                    )

                prev_paren = if_stack[-1][3]
                if prev_paren is not None and state.current_parentheses_state != prev_paren:
                    raise WgslTemplateGenerateError(
                        f"Parentheses state mismatch in #elif directive at "
                        f"line {state.current_line + 1}, expected "
                        f"{prev_paren}, got {state.current_parentheses_state}",
                        "code-generation-failed",
                        file_path=state.file_path,
                        line_number=state.current_line + 1,
                    )
                prev_bracket = if_stack[-1][4]
                if prev_bracket is not None and state.current_bracket_state != prev_bracket:
                    raise WgslTemplateGenerateError(
                        f"Bracket state mismatch in #elif directive at "
                        f"line {state.current_line + 1}, expected "
                        f"{prev_bracket}, got {state.current_bracket_state}",
                        "code-generation-failed",
                        file_path=state.file_path,
                        line_number=state.current_line + 1,
                    )

                if stripped[6:].strip() != "":
                    raise WgslTemplateGenerateError(
                        f"Unexpected content after #endif at line {state.current_line + 1}",
                        "code-generation-failed",
                        file_path=state.file_path,
                        line_number=state.current_line + 1,
                    )
                output("raw", "}\n")
                initial, endings = selector_stack.pop()
                endings.update(selector_context)
                if if_stack[-1][0] != "else":
                    endings.update(initial)
                selector_context = endings
                initial_declaration, declaration_endings = declaration_stack.pop()
                declaration_endings.update(declaration_context)
                if if_stack[-1][0] != "else":
                    declaration_endings.update(initial_declaration)
                declaration_context = declaration_endings
                initial_blocks, block_endings = block_stack.pop()
                block_endings.update(block_context)
                if if_stack[-1][0] != "else":
                    block_endings.update(initial_blocks)
                block_context = block_endings
                initial_square_bracket, square_bracket_endings = square_bracket_stack.pop()
                square_bracket_endings.update(square_bracket_context)
                if if_stack[-1][0] != "else":
                    square_bracket_endings.update(initial_square_bracket)
                square_bracket_context = square_bracket_endings
                if_stack.pop()
            else:
                if stripped in ("#use", "#param", "#if", "#elif"):
                    raise WgslTemplateGenerateError(
                        f"Missing content after preprocessor directive at line {state.current_line + 1}",
                        "code-generation-failed",
                        file_path=state.file_path,
                        line_number=state.current_line + 1,
                    )
                raise WgslTemplateGenerateError(
                    f"Unknown preprocessor directive: {stripped} at line {state.current_line + 1}",
                    "code-generation-failed",
                    file_path=state.file_path,
                    line_number=state.current_line + 1,
                )
            previous_line_was_empty = True
        else:
            process_current_line(line)


# ----------------------------------------------------------------------
# Public API
# ----------------------------------------------------------------------


def generate(
    file_path: str,
    repo: TemplateRepository,
    code_generator: StaticCodeGenerator,
    *,
    preserve_code_reference: bool = False,
) -> GenerateResult:
    """Run PASS2 on a single template, returning the per-template result."""

    template = repo.templates.get(file_path)
    if template is None or not isinstance(template, TemplatePass1):
        raise WgslTemplateGenerateError(
            f"Template not found for file: {file_path}",
            "generator-not-found",
            file_path=file_path,
        )

    state = _GeneratorState(
        repo=repo,
        pass1=list(template.pass1),
        code_generator=code_generator,
        file_path=file_path,
    )

    _generate_impl(state, preserve_code_reference)

    if state.loops:
        raise WgslTemplateGenerateError(
            "Unclosed template loop",
            "code-generation-failed",
            file_path=state.file_path,
            line_number=state.loops[-1].line_number,
        )

    if state.preprocess_if_stack:
        kinds = ", ".join(str(entry[0]) for entry in state.preprocess_if_stack)
        raise WgslTemplateGenerateError(
            f"Unclosed preprocessor directive: {kinds}",
            "code-generation-failed",
        )
    if state.current_function_call:
        names = ", ".join(c.name for c in state.current_function_call)
        raise WgslTemplateGenerateError(
            f"Unclosed function call: {names}",
            "code-generation-failed",
        )
    if state.current_parentheses_state != 0:
        raise WgslTemplateGenerateError(
            "Unmatched parentheses at the end of processing",
            "code-generation-failed",
        )

    if state.main_function == "started":
        raise WgslTemplateGenerateError(
            "Main function context started but not ended at the end of processing",
            "code-generation-failed",
        )
    if state.current_bracket_state != 0:
        raise WgslTemplateGenerateError(
            "Unmatched brackets at the end of processing",
            "code-generation-failed",
        )

    state.result = _merge_adjacent_segments(state.result)

    sorted_params = {k: state.used_params[k] for k in sorted(state.used_params)}
    sorted_variables = {k: state.used_variables[k] for k in sorted(state.used_variables)}

    return GenerateResult(
        code=code_generator.emit(state.result),
        params=sorted_params,
        variables=sorted_variables,
        has_main_function=(state.main_function == "ended"),
    )


def generate_directory(
    repo: TemplateRepository,
    code_generator: StaticCodeGenerator,
    *,
    preserve_code_reference: bool = False,
) -> TemplateRepository:
    """Run PASS2 on every template in the repository."""

    out_templates: dict[str, object] = {}
    for file_path in repo.templates:
        result = generate(
            file_path,
            repo,
            code_generator,
            preserve_code_reference=preserve_code_reference,
        )
        template = repo.templates[file_path]
        assert isinstance(template, TemplatePass1)
        out_templates[file_path] = TemplatePass2(
            file_path=template.file_path,
            generate_result=result,
        )

    return TemplateRepository(
        base_path=repo.base_path,
        templates=out_templates,
    )
