#pragma once

#include <glm/glm.hpp>
#include <glm/gtc/quaternion.hpp>

class Camera {
public:
  Camera(float phi = -0.70f, float theta = 1.22f, float zoom = 4.0f,
         glm::vec3 lookAt = glm::vec3(0.0f));

  void rotate(float deltaYaw, float deltaPitch);
  void move(float forwardDistance, float rightDistance, float upDistance);
  void update(float aspectRatio);
  void setPose(const glm::vec3 &newPosition, const glm::quat &orientation);
  const glm::mat4& getProjMat() const;
  const glm::vec3& getPosition() const;
  glm::vec3 getForward() const;

private:
  glm::vec3 lookAt;
  glm::vec3 position;
  glm::vec3 up{0.0f, 0.0f, 1.0f};
  glm::mat4 projMat;
};

