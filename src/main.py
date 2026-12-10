from arg_parser import BuildParser, ValidateArgs      

def main():
    args = BuildParser().parse_args()
    ValidateArgs(args)
    args.handler(args)

if __name__ == "__main__":
    main()
