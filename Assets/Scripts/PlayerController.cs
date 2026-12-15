using System.Collections;
using System.Collections.Generic;
using UnityEngine;
#if ENABLE_INPUT_SYSTEM
using UnityEngine.InputSystem;
#endif

public class PlayerController : MonoBehaviour
{
    public float speed = 500f;
    private Rigidbody rb;

    void Start()
    {
        rb = GetComponent<Rigidbody>();
    }

    private void Update()
    {
        float moveHorizontal = 0f;
        float moveVertical = 0f;

#if ENABLE_INPUT_SYSTEM
        var keyboard = Keyboard.current;
        if (keyboard != null)
        {
            if (keyboard.aKey.isPressed || keyboard.leftArrowKey.isPressed) moveHorizontal -= 1f;
            if (keyboard.dKey.isPressed || keyboard.rightArrowKey.isPressed) moveHorizontal += 1f;
            if (keyboard.sKey.isPressed || keyboard.downArrowKey.isPressed) moveVertical -= 1f;
            if (keyboard.wKey.isPressed || keyboard.upArrowKey.isPressed) moveVertical += 1f;
        }
#else
        moveHorizontal = Input.GetAxis("Horizontal");
        moveVertical = Input.GetAxis("Vertical");
#endif

        Vector3 movement = new Vector3(moveHorizontal, 0.0f, moveVertical);
        if (rb != null)
        {
            rb.AddForce(movement * speed * Time.deltaTime);
        }
    }
}
