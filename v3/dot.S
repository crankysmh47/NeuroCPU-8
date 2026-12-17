.text
.global dot
.type dot, @function
dot:
    movw r26,r24
    movw r30,r22
    clr r22
    clr r23
    clr r24
    clr r25
    tst r20
    breq 2f
1:
    ld r18,X+
    lpm r19,Z+
    muls r18,r19
    clr r21
    sbrc r1,7
    com r21
    add r22,r0
    adc r23,r1
    adc r24,r21
    adc r25,r21
    dec r20
    brne 1b
2:
    clr r1
    ret
.size dot,.-dot
