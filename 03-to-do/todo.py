# take input from user 
import random

# store to-do in array and take multiple
arr = []
import os

if os.path.exists('task.txt'):          # diary hai kya?
    with open('task.txt') as f:
        for line in f:
            number, kaam = line.strip().split(',', 1)
            arr.append([int(number), kaam])
    print(arr)

while True:
    # add
    user_input = input('type something...')
    if user_input == 'done':
        with open('task.txt' , 'w') as f:
            for i in arr:
                f.write(str(i[0]) +',' + i[1]+'\n')
        break
    # edit 
    if user_input == 'edit':
        text = input('type edited idx: ')
        if not text.isdigit():
            print('sirf number likho')
            continue
        find = int(text)
        found = False
        for i in arr:
            if i[0] == find:
                i[1] = input('naya task likho: ')
                found = True
                break
        if not found:
            print('ye ID nahi mili')
        print(arr)
        continue
    # delete
    if user_input == 'delete':
        text = input('type delete idx: ')
        if not text.isdigit():
            print('sirf number likho')
            continue
        find = int(text)
        found = False
        for i in arr:
            if i[0] == find:
                arr.remove(i)
                found = True
                break
        if not found:
            print('ye ID nahi mili')
        print(arr)
        continue

    arr.append([random.randint(1, 1000), user_input])
    print(arr)
