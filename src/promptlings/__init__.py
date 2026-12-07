import asyncio
import os
import platform
from argparse import ArgumentParser
from dataclasses import dataclass
from pathlib import Path

import ollama
from pydantic import BaseModel, ValidationError

from . import tools

debug_enabled: bool = False


def debug(*args, **kwargs) -> None:
    if debug_enabled:
        print(*args, **kwargs)


def main() -> None:
    global debug_enabled

    parser = ArgumentParser(description="The official compiler of promptlings")
    parser.add_argument("--model", "-m", help="The model to use", default="gemma4:e4b")
    parser.add_argument(
        "--debug", help="Print excessive debug information", action="store_true"
    )

    subparsers = parser.add_subparsers()

    check = subparsers.add_parser("check")
    check.set_defaults(subcmd="check")

    run = subparsers.add_parser("run")
    run.set_defaults(subcmd="run")

    parser.add_argument(
        "--language",
        "-L",
        help="The language to compile into and run",
        default="python3",
    )

    parser.add_argument(
        "--compiler", "-C", help="Hint to the compiler to use", default=None
    )

    parser.add_argument("source", help="The source promptlings file", type=Path)

    arguments = parser.parse_args()

    debug_enabled = arguments.debug

    if arguments.subcmd == "run":
        compile_and_run(
            arguments.source, arguments.language, arguments.compiler, arguments.model
        )
    elif arguments.subcmd == "check":
        compile_and_run(
            arguments.source,
            arguments.language,
            arguments.compiler,
            arguments.model,
            True,
        )


@dataclass
class CompilationResult(BaseModel):
    """The result of a compilation"""

    artifact: str
    """
    The compilation artifact as a string. May be an empty string if there are compilation errors.

    This cannot refrence a path, it must be the content of the file itself.

    Example:
        A hello world program in python would have this artifact:
            "print('Hello World!')"
        , NOT:
            "src/hello_world.py"
    """

    compilation_command: str
    """
    The compilation and execution command. May be an empty string if there are compilation errors.
    
    Despite the name, this command must also execute the binary. This command is directly run
    with os.system(compilation_command).

    Any instances of `{artifact_path}` is replace with the relative path to the compilation artifact.

    `{artifact_path}` MUST be used at least once.

    Example:
        `python3 {artifact_path}` may turn into `python3 target/artifact.py`

        Invalid:
            - `python3`
            - `clang path/to/promptlings/source/main.promptlings && ./main`
            - `gcc path/to/promptlings/source/main.c && ./main`

        Valid:
            - `python3 {artifact_path}`. This is usually the correct answer for python.
            - `clang -O3 {artifact_path} -o ./main && ./main`
            - `gcc {artifact_path} -o main && ./main`
    """

    warnings: list[CompilationWarning]
    """A list of compiler emitted warnings. May be empty if there are no warnings."""

    errors: list[CompilationError]
    """
    A list of compiler emitted errors. May be empty if there are no errors.

    Providing any errors discards the artifact and does not run the compilation command.

    Try to error as little as possible and instead generate additional code.
    You may however throw errors if you find logic errors in the code.
    """


@dataclass
class CompilationWarning(BaseModel):
    """A compilation warning"""

    source_file: str
    """The path to the file the warning was encountered in"""

    line: int
    """The line the warning was found in"""

    snippet: str
    """A multi-line string snipped of the erroneous code with a cursor pointing to it"""

    reason: str
    """A short single line warning reason heading"""

    suggestion: str
    """A short suggestion on how to resolve the warning"""


@dataclass
class CompilationError(BaseModel):
    """A compilation error"""

    source_file: str
    """The path to the file the error was encountered in"""

    line: int
    """The line the error was found in"""

    snippet: str
    """A multi-line string snipped of the erroneous code with a cursor pointing to it"""

    reason: str
    """A short single line error reason heading"""

    suggestion: str = ""
    """A short suggestion on how to resolve the error. May be an empty string."""


client = ollama.AsyncClient()


async def chat_debuggable(structured_mode, **kwargs) -> tuple[str, str, list]:
    stream = await client.chat(
        **{"format": CompilationResult.model_json_schema()}
        if structured_mode
        else {"tools": tools.tools},
        **kwargs,
    )

    content = ""
    thinking = ""
    tool_calls = []

    try:
        async for chunk in stream:
            if chunk.message.content:
                if not structured_mode and len(chunk.message.content) > 0:
                    debug("Incorrect answer, early return")
                    return (content, thinking, tool_calls)
                else:
                    debug(chunk.message.content, end="", flush=True)
                    content += chunk.message.content
            if chunk.message.thinking:
                debug(f"\x1b[90m{chunk.message.thinking}\x1b[39m", end="", flush=True)
                thinking += chunk.message.thinking
            if chunk.message.tool_calls:
                debug(f"\n\x1b[94m{chunk.message.tool_calls}\x1b[39m")
                tool_calls.extend(chunk.message.tool_calls)

        return (content, thinking, tool_calls)
    finally:
        await stream.aclose()


def compile_and_run(
    source: Path,
    language: str,
    compiler: str | None,
    model: str,
    check: bool = False,
) -> None:
    compile_prompt = f'''
        You act as the promptlings compiler. Your task is to generate a single file
        for the given language from the promptlings source files.

        There is no formal promptlings syntax or grammar, however you must understand everything.
        This means some files may look extremely similar to other languages. These files do not need
        to be copied perfectly, as long as the target project compiles. In general, the promptlings
        file logic may only need to be roughly copied, as long as the end result stays similar.
        Function implementations or similar may also need to be generated.

        Should the files be to complex, you may also issue a warning or error for that.

        Your source file is {source}.
        Your target language is {language}.
        Your compiler hint (optional, for the compilation command) is {compiler}.

        You may need to read additional files for import/include statements.
        You must check additional files if they are used by the code. You may use your
        tools to do so.
        You can only output to a single file, so dependencies may be assumed to exist.

        Your target platform is {platform.platform()}.

        This is the json schema your output must match:
        {CompilationResult.model_json_schema()}

        This is the python source for the json:
        ```py
        @dataclass
        class CompilationResult(BaseModel):
            """The result of a compilation"""
        
            artifact: str
            """
            The compilation artifact as a string. May be an empty string if there are compilation errors.
        
            This cannot refrence a path, it must be the content of the file itself.
        
            Example:
                A hello world program in python would have this artifact:
                    "print('Hello World!')"
                , NOT:
                    "src/hello_world.py"
            """
        
            compilation_command: str
            """
            The compilation and execution command. May be an empty string if there are compilation errors.
            
            Despite the name, this command must also execute the binary. This command is directly run
            with os.system(compilation_command).
        
            Any instances of `{{artifact_path}}` is replace with the relative path to the compilation artifact.
        
            `{{artifact_path}}` MUST be used at least once.
        
            Example:
                `python3 {{artifact_path}}` may turn into `python3 target/artifact.py`
        
                Invalid:
                    - `python3`
                    - `clang path/to/promptlings/source/main.promptlings && ./main`
                    - `gcc path/to/promptlings/source/main.c && ./main`
        
                Valid:
                    - `python3 {{artifact_path}}`. This is usually the correct answer for python.
                    - `clang -O3 {{artifact_path}} -o ./main && ./main`
                    - `gcc {{artifact_path}} -o main && ./main`
            """
        
            warnings: list[CompilationWarning]
            """A list of compiler emitted warnings. May be empty if there are no warnings."""
        
            errors: list[CompilationError]
            """
            A list of compiler emitted errors. May be empty if there are no errors.
        
            Providing any errors discards the artifact and does not run the compilation command.
        
            Try to error as little as possible and instead generate additional code.
            You may however throw errors if you find logic errors in the code.
            """
        
        
        @dataclass
        class CompilationWarning(BaseModel):
            """A compilation warning"""
        
            source_file: str
            """The path to the file the warning was encountered in"""
        
            line: int
            """The line the warning was found in"""
        
            snippet: str
            """A multi-line string snipped of the erroneous code with a cursor pointing to it"""
        
            reason: str
            """A short single line warning reason heading"""
        
            suggestion: str
            """A short suggestion on how to resolve the warning"""
        
        
        @dataclass
        class CompilationError(BaseModel):
            """A compilation error"""
        
            source_file: str
            """The path to the file the error was encountered in"""
        
            line: int
            """The line the error was found in"""
        
            snippet: str
            """A multi-line string snipped of the erroneous code with a cursor pointing to it"""
        
            reason: str
            """A short single line error reason heading"""
        
            suggestion: str = ""
            """A short suggestion on how to resolve the error. May be an empty string."""
        ```

        Your output MUST be raw json and MUST NOT contain markdown delimiters.
        '''

    debug(compile_prompt)

    history = [
        {"role": "system", "content": compile_prompt},
        # {
        #     "role": "tool",
        #     "tool_name": "read_source",
        #     "content": str(tools.read_source(source)),
        # },
    ]

    worker_loop = asyncio.new_event_loop()

    compilation_finished = False
    structured_mode = False

    while not compilation_finished:
        gen_future = worker_loop.create_task(
            chat_debuggable(
                structured_mode,
                model=model,
                messages=history,
                stream=True,
                think=True,
            )
        )

        content, thinking, tool_calls = worker_loop.run_until_complete(gen_future)

        history.append(
            {
                "role": "assistant",
                "content": content,
                "thinking": thinking,
                "tool_calls": tool_calls,
            }
        )

        if tool_calls or False:
            for tc in tool_calls:
                func_index = [f.__name__ for f in tools.tools].index(tc.function.name)
                func = tools.tools[func_index]
                tool_result = func(**tc.function.arguments)

                history.append(
                    {
                        "role": "tool",
                        "tool_name": tc.function.name,
                        "content": str(tool_result),
                    }
                )
        else:
            structured_mode = True
            history.append(
                {"role": "system", "content": "Complete the structured output."}
            )

        if content:
            try:
                validated: CompilationResult = CompilationResult.model_validate_json(
                    content
                )

                if not "{artifact_path}" in validated.compilation_command:
                    debug("Invalid compilation command")
                    history.append(
                        {
                            "role": "system",
                            "content": "`{artifact_path}` not in compilation command",
                        }
                    )
                    continue

                debug("Validated")

                compilation_finished = True

                for warning in validated.warnings:
                    debug(f"\x1b[38;5;172mwarning\x1b[39m: {warning.reason}")
                    debug(f"\t--> {warning.source_file}:{warning.line}")

                    debug(warning.snippet)

                    if warning.suggestion:
                        debug(f"\x1b[92msuggestion\x1b[39m: {warning.suggestion}")

                    debug()

                for error in validated.errors:
                    debug(f"\x1b[31merror\x1b[39m: {error.reason}")
                    debug(f"\t--> {error.source_file}:{error.line}")

                    debug(error.snippet)

                    if error.suggestion:
                        debug(f"\x1b[92msuggestion\x1b[39m: {error.suggestion}")

                    debug()

                if not validated.errors and not check:
                    artifact_dir = f"target/{language}{f'/{compiler}' if compiler is not None else ''}"
                    artifact_path = f"{artifact_dir}/artifact"

                    os.makedirs(artifact_dir, exist_ok=True)
                    with open(artifact_path, "w") as f:
                        f.write(validated.artifact)

                    debug("Wrote artifact")

                    finished_compilation_command = (
                        validated.compilation_command.replace(
                            "{artifact_path}", artifact_path
                        )
                    )

                    os.system(finished_compilation_command)

            except ValidationError as e:
                debug()
                debug(e)

                history.append(
                    {"role": "system", "content": f"Invalid structured output: {e}"}
                )
