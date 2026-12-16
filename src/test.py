
def main() -> str:
    test = ["fanilo", "hery", "aina"]
    return "\n".join(test)


if __name__ == "__main__":
    print(main())


#test moulinette: uv run python -m moulinette grade_student_answers --set private ../data/output/function_result_tests.json/
#take data: uv run python -m moulinette prepare_exercises --set private