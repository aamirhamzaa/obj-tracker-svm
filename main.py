import capture

def main():
    print("""
BOTTLE COUNTER (OpenCV ONLY)
1. Capture Bottle Samples
2. Detect & Count Bottles
3. Exit
""")
    choice = input("Enter choice: ").strip()

    if choice == '1':
        capture.run()

    elif choice == '2':
        import detect   # IMPORTANT: lazy import
        detect.run()

    else:
        print("Goodbye")


if __name__ == "__main__":
    main()
